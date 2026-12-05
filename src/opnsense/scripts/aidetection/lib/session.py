import logging
import time
from enum import Enum

from .detector import Detector
from .flows import LINKTYPE_ETHERNET, FlowMeter
from .models import ModelStatus
from .runtime import RuntimeFactory

log = logging.getLogger('aidetection')


class SessionState(str, Enum):
    STOPPED = 'STOPPED'
    STARTING = 'STARTING'
    RUNNING = 'RUNNING'
    STOPPING = 'STOPPING'
    ERROR = 'ERROR'


S = SessionState
TRANSITIONS = frozenset({
    (S.STOPPED, S.STARTING),
    (S.STARTING, S.RUNNING),
    (S.STARTING, S.ERROR),
    (S.RUNNING, S.STOPPING),
    (S.RUNNING, S.ERROR),
    (S.STOPPING, S.STOPPED),
    (S.ERROR, S.STARTING),
    (S.ERROR, S.STOPPED),
})


class InvalidTransition(Exception):
    pass


class SessionError(Exception):
    pass


class DetectionSession:
    """
    Capture -> flow meter (icsflow/1) -> batches of closed flows -> ONNX model -> result store.
    Flows close `interval` seconds after their first packet, when a later packet or an idle tick
    (the source yields None every second without traffic) passes that time.
    """

    def __init__(self, settings, registry, source, store, status, batch_size=256, batch_timeout=1.0,
                 status_interval=1.0, runtime_factory=RuntimeFactory, clock=time.time):
        self.settings = settings
        self.registry = registry
        self.source = source
        self.store = store
        self.status = status
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout
        self.status_interval = status_interval
        self.runtime_factory = runtime_factory
        self.clock = clock
        self.meter = None
        self.state = SessionState.STOPPED
        self.session_id = None
        self.started_at = None
        self.detector = None
        self.packets = 0
        self.flows = 0
        self.anomalies = 0
        self._packets_stored = 0
        self.error = None
        self.batch = []
        self.batch_started = None
        self._stop_requested = False
        self._last_report = 0.0

    def transition(self, new_state):
        if (self.state, new_state) not in TRANSITIONS:
            raise InvalidTransition('%s -> %s' % (self.state.value, new_state.value))
        log.info('state %s -> %s', self.state.value, new_state.value)
        self.state = new_state
        self._report()

    def stop(self):
        self._stop_requested = True
        if self.source is not None:
            self.source.close()

    def run(self):
        self.error = None
        self.transition(SessionState.STARTING)
        try:
            self._start()
        except Exception as e:
            self._fail(str(e))
            return self.state
        self.transition(SessionState.RUNNING)
        if self.session_id is not None:
            self.store.set_state(self.session_id, SessionState.RUNNING.value)
        try:
            for item in self.source.frames():
                if self._stop_requested and self.state == SessionState.RUNNING:
                    self.transition(SessionState.STOPPING)
                    self.source.close()
                if item is None:
                    now = self.clock()
                    closed = self.meter.expire(now) if len(self.meter) else ()
                else:
                    # capture timestamps share the wall clock and spare a clock read per frame,
                    # which costs ~16 us on hypervisors without a usable TSC
                    now, linktype, frame = item
                    if linktype != LINKTYPE_ETHERNET:
                        raise SessionError('link type %d is not supported, flows need Ethernet frames' % linktype)
                    closed = self.meter.add(now, frame)
                if closed:
                    if not self.batch:
                        self.batch_started = now
                    self.batch.extend(closed)
                if self.batch and (len(self.batch) >= self.batch_size or now - self.batch_started >= self.batch_timeout):
                    self.flush_batch()
                if item is None and now - self._last_report >= self.status_interval:
                    self._report()
            if self._stop_requested or self.source.finite:
                if self.state == SessionState.RUNNING:
                    self.transition(SessionState.STOPPING)
                self.batch.extend(self.meter.flush())
                self.flush_batch()
                self.store.end_session(self.session_id, SessionState.STOPPED.value)
                log.info('%s', self.source.describe_exit())
                self.transition(SessionState.STOPPED)
            else:
                self.batch.extend(self.meter.flush())
                self.flush_batch()
                self._fail(self.source.describe_exit())
        except Exception as e:
            log.exception('detection loop failed')
            self._fail(str(e))
        finally:
            self.source.close()
        return self.state

    def _start(self):
        s = self.settings
        info = self.registry.get(s.model_id) if s.model_id else None
        m = info.manifest if info is not None else None
        self.started_at = time.time()
        self.packets = self.flows = self.anomalies = self._packets_stored = 0
        self.meter = None
        self.session_id = self.store.begin_session({
            'model_id': s.model_id,
            'model_version': m.version if m else None,
            'model_sha256': m.sha256 if m else None,
            'interface': s.interface,
        })
        if not s.model_id:
            raise SessionError('no model selected')
        if info is None:
            raise SessionError('model %r not found in %s' % (s.model_id, s.model_dir))
        if info.status != ModelStatus.VALID:
            raise SessionError('model %r is invalid: %s' % (s.model_id, '; '.join(info.errors)))
        if not s.interface:
            raise SessionError('no interface selected')
        runtime = self.runtime_factory.create(info)
        self.detector = Detector(runtime, m)
        interval = s.flow_interval or m.flow_interval
        self.meter = FlowMeter(interval)
        log.info('model %s %s loaded (%d classes, %d features, %s)', m.id, m.version, len(m.classes),
                 len(m.feature_names), getattr(runtime, 'name', '') or 'runtime')
        if abs(interval - m.flow_interval) > 1e-9:
            log.warning('flow window %.3f s differs from the %.3f s the model was trained with, '
                        'flow features and detection accuracy will differ', interval, m.flow_interval)
        self.source.open()
        log.info('capturing on %s%s, flow window %.3f s', s.interface,
                 ' (filter: %s)' % s.capture_filter if s.capture_filter else '', interval)
        if self._stop_requested:
            self.source.close()

    def _fail(self, message):
        log.error('%s', message)
        self.error = message
        if self.session_id is not None:
            try:
                self.store.end_session(self.session_id, SessionState.ERROR.value, message)
            except Exception:
                log.exception('cannot close session %s', self.session_id)
        if self.state == SessionState.STOPPING:
            self.transition(SessionState.STOPPED)
        else:
            self.transition(SessionState.ERROR)

    def flush_batch(self):
        if not self.batch:
            return
        batch, self.batch = self.batch, []
        detections = self.detector.classify(batch)
        self.packets = self.meter.packets
        self.store.add(self.session_id, detections, self.settings.log_normal, self.packets - self._packets_stored)
        self._packets_stored = self.packets
        self.store.prune(self.settings.retention)
        self.flows += len(detections)
        self.anomalies += sum(1 for d in detections if d.is_anomaly)
        self._report()

    def _report(self):
        self._last_report = self.clock()
        try:
            self.status.write(
                self.state.value,
                {'session_id': self.session_id, 'model_id': self.settings.model_id,
                 'interface': self.settings.interface, 'started_at': self.started_at,
                 'flow_interval': self.meter.interval if self.meter is not None else None},
                {'packets': self.meter.packets if self.meter is not None else self.packets,
                 'flows': self.flows, 'anomalies': self.anomalies},
                self.error,
            )
        except OSError:
            log.exception('cannot write status file')
