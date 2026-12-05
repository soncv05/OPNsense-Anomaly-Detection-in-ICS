<script>
    $(document).ready(function () {
        const STATE_CLASS = {STOPPED: 'default', STARTING: 'info', RUNNING: 'success', STOPPING: 'warning', ERROR: 'danger'};
        const STATE_TEXT = {
            STOPPED: "{{ lang._('Stopped') }}",
            STARTING: "{{ lang._('Starting') }}",
            RUNNING: "{{ lang._('Detecting') }}",
            STOPPING: "{{ lang._('Stopping') }}",
            ERROR: "{{ lang._('Error') }}"
        };
        let eventSource = null;
        let lastReload = 0;

        function esc(value) {
            return $('<div/>').text(value === null || value === undefined ? '' : String(value)).html();
        }

        function formatTime(ts) {
            if (!ts) {
                return '';
            }
            const d = new Date(ts * 1000);
            return d.toLocaleString() + '.' + String(d.getMilliseconds()).padStart(3, '0');
        }

        function renderStatus(status) {
            const state = status.state || 'STOPPED';
            $('#session_state').attr('class', 'label label-' + (STATE_CLASS[state] || 'default')).text(STATE_TEXT[state] || state);
            $('#session_model').text(status.model_id || '-');
            $('#session_interface').text(status.interface || '-');
        }

        function renderStats(packets, flows, anomalies, perClass) {
            $('#stat_packets').text(packets || 0);
            $('#stat_flows').text(flows || 0);
            $('#stat_anomalies').text(anomalies || 0);
            $('#stat_ratio').text(flows ? (100 * anomalies / flows).toFixed(2) + ' %' : '-');
            const $tbody = $('#stat_classes').empty();
            const total = flows || 0;
            (perClass || []).forEach(function (c) {
                const pct = total ? (100 * c.count / total).toFixed(2) : '0.00';
                $tbody.append('<tr><td>' + esc(c.label) + '</td><td class="text-right">' + esc(c.count) +
                    '</td><td class="text-right">' + pct + ' %</td></tr>');
            });
            if (!(perClass || []).length) {
                $tbody.append('<tr><td colspan="3" class="text-muted">{{ lang._('No flows classified yet.') }}</td></tr>');
            }
        }

        function loadStats() {
            ajaxGet('/api/aidetection/results/stats', {session: $('#filter_session').val() || ''}, function (data) {
                if (!data) {
                    return;
                }
                renderStatus(data.status || {});
                renderStats(data.packets, data.flows, data.anomalies, data.per_class);
                const $label = $('#filter_label');
                const current = $label.val();
                $label.find('option:not(:first)').remove();
                (data.anomaly_classes || []).forEach(c => $label.append($('<option/>').val(c.label_id).text(c.label)));
                $label.val(current).selectpicker('refresh');
            });
        }

        function loadSessions() {
            ajaxGet('/api/aidetection/results/sessions', {}, function (data) {
                const $sel = $('#filter_session');
                const current = $sel.val();
                $sel.find('option:not(:first)').remove();
                $sel.append($('<option/>').val('all').text("{{ lang._('All sessions') }}"));
                ((data && data.rows) || []).forEach(function (s) {
                    $sel.append($('<option/>').val(s.id).text('#' + s.id + ' ' + formatTime(s.started_at) + ' ' + s.model_id + ' (' + s.state + ')'));
                });
                $sel.val(current || '').selectpicker('refresh');
            });
        }

        $('#grid-results').UIBootgrid({
            search: '/api/aidetection/results/search',
            options: {
                selection: false,
                multiSelect: false,
                rowCount: [20, 50, 100, 500],
                requestHandler: function (request) {
                    request.session = $('#filter_session').val() || '';
                    request.label = $('#filter_label').val() || '';
                    return request;
                },
                formatters: {
                    time: function (column, row) {
                        return esc(formatTime(row.ts));
                    },
                    endpoint: function (column, row) {
                        const addr = row[column.id];
                        const macs = row[column.id === 'src' ? 'src_macs' : 'dst_macs'];
                        return esc(addr) + (macs && macs !== addr ? '<br/><small class="text-muted">' + esc(macs) + '</small>' : '');
                    },
                    duration: function (column, row) {
                        return ((row.ts_end - row.ts) * 1000).toFixed(1) + ' ms';
                    },
                    label: function (column, row) {
                        return '<span class="label label-danger">' + esc(row.label) + '</span>';
                    },
                    score: function (column, row) {
                        return esc(Number(row.score).toPrecision(4));
                    }
                }
            }
        });

        $('#filter_session, #filter_label').on('changed.bs.select change', function () {
            $('#grid-results').bootgrid('reload');
            if (this.id === 'filter_session') {
                loadStats();
            }
        });
        $('#refresh_results').click(function () {
            $('#grid-results').bootgrid('reload');
            loadStats();
            loadSessions();
        });

        function stopLive() {
            if (eventSource !== null) {
                eventSource.close();
                eventSource = null;
            }
            $('#live_indicator').hide();
        }

        function startLive() {
            stopLive();
            eventSource = new EventSource('/api/aidetection/results/stream');
            $('#live_indicator').show();
            eventSource.onmessage = function (event) {
                const data = JSON.parse(event.data);
                renderStatus(data.status || {});
                const viewingCurrent = ($('#filter_session').val() || '') === '' ||
                    String($('#filter_session').val()) === String(data.session_id);
                if (viewingCurrent) {
                    renderStats(data.packets, data.flows, data.anomalies, data.per_class);
                }
                const newAnomalies = (data.rows || []).some(r => r.is_anomaly);
                if (newAnomalies && viewingCurrent && Date.now() - lastReload > 2000) {
                    lastReload = Date.now();
                    $('#grid-results').bootgrid('reload');
                    loadStats();
                }
            };
        }

        $('#live_update').change(function () {
            if ($(this).is(':checked')) {
                startLive();
            } else {
                stopLive();
            }
        });
        $(window).on('beforeunload', stopLive);

        updateServiceControlUI('aidetection');
        loadSessions();
        loadStats();
        startLive();
    });
</script>

<div class="content-box">
    <div class="col-md-12 __mt">
        <p>
            {{ lang._('State') }}: <span id="session_state" class="label label-default">-</span>
            &nbsp; {{ lang._('Model') }}: <strong id="session_model">-</strong>
            &nbsp; {{ lang._('Interface') }}: <strong id="session_interface">-</strong>
        </p>
        <div class="row">
            <div class="col-md-4">
                <table class="table table-condensed">
                    <tr><td>{{ lang._('Packets captured') }}</td><td class="text-right"><strong id="stat_packets">0</strong></td></tr>
                    <tr><td>{{ lang._('Flows classified') }}</td><td class="text-right"><strong id="stat_flows">0</strong></td></tr>
                    <tr><td>{{ lang._('Anomalous flows') }}</td><td class="text-right"><strong id="stat_anomalies" class="text-danger">0</strong></td></tr>
                    <tr><td>{{ lang._('Anomaly ratio') }}</td><td class="text-right" id="stat_ratio">-</td></tr>
                </table>
            </div>
            <div class="col-md-8">
                <table class="table table-condensed table-striped">
                    <thead><tr><th>{{ lang._('Class') }}</th><th class="text-right">{{ lang._('Flows') }}</th><th class="text-right">{{ lang._('Share') }}</th></tr></thead>
                    <tbody id="stat_classes"></tbody>
                </table>
            </div>
        </div>
        <div class="row">
            <div class="col-md-12">
                <select id="filter_session" class="selectpicker" data-width="320px">
                    <option value="">{{ lang._('Current session') }}</option>
                </select>
                <select id="filter_label" class="selectpicker" data-width="220px">
                    <option value="">{{ lang._('All attack classes') }}</option>
                </select>
                <label class="__ml"><input type="checkbox" id="live_update" checked> {{ lang._('Live update') }}</label>
                <span id="live_indicator" class="label label-success" style="display:none"><i class="fa fa-circle"></i> {{ lang._('live') }}</span>
                <button id="refresh_results" type="button" class="btn btn-default pull-right">
                    <span>{{ lang._('Refresh') }}</span> <span class="fa fa-refresh"></span>
                </button>
            </div>
        </div>
        <table id="grid-results" class="table table-condensed table-hover table-striped table-responsive">
            <thead>
            <tr>
                <th data-column-id="id" data-type="numeric" data-identifier="true" data-visible="false">{{ lang._('ID') }}</th>
                <th data-column-id="ts" data-formatter="time" data-width="14em">{{ lang._('Flow start') }}</th>
                <th data-column-id="ts_end" data-formatter="duration" data-width="6em" data-sortable="false">{{ lang._('Duration') }}</th>
                <th data-column-id="src" data-formatter="endpoint">{{ lang._('Source') }}</th>
                <th data-column-id="dst" data-formatter="endpoint">{{ lang._('Destination') }}</th>
                <th data-column-id="protocol" data-type="string" data-width="7em">{{ lang._('Protocol') }}</th>
                <th data-column-id="packets" data-type="numeric" data-width="6em">{{ lang._('Packets') }}</th>
                <th data-column-id="bytes" data-type="numeric" data-width="7em">{{ lang._('Bytes') }}</th>
                <th data-column-id="label" data-formatter="label">{{ lang._('Class') }}</th>
                <th data-column-id="score" data-formatter="score" data-width="6em">{{ lang._('Score') }}</th>
                <th data-column-id="src_ips" data-visible="false" data-sortable="false">{{ lang._('Source IPs') }}</th>
                <th data-column-id="dst_ips" data-visible="false" data-sortable="false">{{ lang._('Destination IPs') }}</th>
                <th data-column-id="session_id" data-type="numeric" data-visible="false" data-width="5em">{{ lang._('Session') }}</th>
            </tr>
            </thead>
            <tbody></tbody>
        </table>
        <p class="text-muted">{{ lang._('Only flows classified as an attack are listed. A flow groups the frames between two addresses (IPv4, or MAC for ARP, LLDP and PRP) of one protocol within the flow window of the model. Score: class probability, SVM decision value or anomaly score, depending on the model. Detection only: traffic is not blocked.') }}</p>
    </div>
</div>
