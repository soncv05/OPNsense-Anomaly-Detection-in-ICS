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

        function formatTime(ts) {
            if (!ts) {
                return '';
            }
            const d = new Date(ts * 1000);
            return d.toLocaleString() + '.' + String(d.getMilliseconds()).padStart(3, '0');
        }

        function renderSession(data) {
            const state = data.state || 'STOPPED';
            $('#session_state').attr('class', 'label label-' + (STATE_CLASS[state] || 'default')).text(STATE_TEXT[state] || state);
            $('#session_model').text(data.model_id || '-');
            $('#session_interface').text(data.interface || '-');
            $('#session_flow_interval').text(data.flow_interval ? +(data.flow_interval * 1000).toFixed(3) + ' ms' : '-');
            $('#session_packets').text(data.packets || 0);
            $('#session_flows').text(data.flows || 0);
            $('#session_anomalies').text(data.anomalies || 0);
            $('#session_started').text(formatTime(data.started_at) || '-');
            if (data.error) {
                $('#session_error').text(data.error).closest('tr').show();
            } else {
                $('#session_error').closest('tr').hide();
            }
            if (data.enabled && data.configured_model && !data.model_available) {
                $('#missing_model_name').text(data.configured_model);
                $('#missing_model').show();
            } else {
                $('#missing_model').hide();
            }
        }

        function refreshSession() {
            ajaxGet('/api/aidetection/service/session', {}, function (data) {
                if (data) {
                    renderSession(data);
                }
            });
        }

        function esc(value) {
            return $('<div/>').text(value === null || value === undefined ? '' : String(value)).html();
        }

        function showModel(id) {
            ajaxGet('/api/aidetection/models/get/' + encodeURIComponent(id), {}, function (m) {
                if (!m || m.status === 'failed') {
                    return;
                }
                const score = m.score || {};
                const training = m.training || {};
                const threshold = (score.threshold === null || score.threshold === undefined) ? '' :
                    ', ' + "{{ lang._('threshold') }} " + Number(score.threshold).toPrecision(6);
                const rows = [
                    ["{{ lang._('ID') }}", m.id],
                    ["{{ lang._('Name') }}", m.name],
                    ["{{ lang._('Version') }}", m.version],
                    ["{{ lang._('Format') }}", m.format + ' (' + m.file + ')'],
                    ["{{ lang._('Task') }}", m.task],
                    ["{{ lang._('Approach') }}", m.approach],
                    ["{{ lang._('Algorithm') }}", m.algorithm],
                    ["{{ lang._('Features') }}", m.features + ' (' + m.feature_spec + '), ' + "{{ lang._('flow window') }} " + m.flow_interval + ' s'],
                    ["{{ lang._('Score') }}", (score.kind || '') + threshold],
                    ["{{ lang._('Classes') }}", (m.classes || []).join(', ')],
                    ["{{ lang._('Normal class') }}", (m.classes || [])[m.normal_class]],
                    ["{{ lang._('Training data') }}", (training.datasets || []).join(', ') + (training.notebook ? ' (' + training.notebook + ')' : '')],
                    ["{{ lang._('SHA256') }}", m.sha256],
                    ["{{ lang._('Size (bytes)') }}", m.size],
                    ["{{ lang._('Created') }}", m.created],
                    ["{{ lang._('Status') }}", m.status],
                ];
                (m.errors || []).forEach(e => rows.push(["{{ lang._('Error') }}", e]));
                Object.entries(m.metrics || {}).forEach(([k, v]) => rows.push([k, typeof v === 'number' ? v.toFixed(4) : v]));
                const html = '<table class="table table-condensed table-striped">' +
                    rows.map(r => '<tr><td style="width:30%"><strong>' + esc(r[0]) + '</strong></td><td style="word-break:break-all">' + esc(r[1]) + '</td></tr>').join('') +
                    '</table>';
                BootstrapDialog.show({
                    type: m.status === 'VALID' ? BootstrapDialog.TYPE_INFO : BootstrapDialog.TYPE_WARNING,
                    title: esc(m.name),
                    message: html,
                    size: BootstrapDialog.SIZE_WIDE,
                    buttons: [{label: "{{ lang._('Close') }}", action: function (dlg) { dlg.close(); }}]
                });
            });
        }

        $('#grid-models').UIBootgrid({
            search: '/api/aidetection/models/search',
            options: {
                selection: false,
                multiSelect: false,
                formatters: {
                    status: function (column, row) {
                        const cls = row.status === 'VALID' ? 'success' : 'danger';
                        let html = '<span class="label label-' + cls + '">' + esc(row.status) + '</span>';
                        if (row.errors) {
                            html += ' <small class="text-danger">' + esc(row.errors) + '</small>';
                        }
                        return html;
                    },
                    percent: function (column, row) {
                        return row[column.id] === null ? '' : esc(row[column.id]) + ' %';
                    },
                    info: function (column, row) {
                        return '<button type="button" class="btn btn-xs btn-default command-model-info" data-row-id="' + esc(row.id) +
                            '" title="{{ lang._('Details') }}"><span class="fa fa-info-circle fa-fw"></span></button>';
                    }
                }
            }
        }).on('loaded.rs.jquery.bootgrid', function () {
            $('.command-model-info').off('click').on('click', function () {
                showModel($(this).data('row-id'));
            });
        });

        mapDataToFormUI({'frm_general': '/api/aidetection/settings/get'}).done(function () {
            formatTokenizersUI();
            $('.selectpicker').selectpicker('refresh');
        });

        $('#reconfigureAct').SimpleActionButton({
            onPreAction: function () {
                const dfObj = new $.Deferred();
                saveFormToEndpoint('/api/aidetection/settings/set', 'frm_general', function () { dfObj.resolve(); }, true, function () { dfObj.reject(); });
                return dfObj;
            },
            onAction: refreshSession
        });
        updateServiceControlUI('aidetection');

        refreshSession();
        setInterval(refreshSession, 2000);
    });
</script>

<div class="content-box">
    <div class="alert alert-warning" id="missing_model" style="display:none; margin: 10px">
        {{ lang._('The configured model is missing or invalid:') }} <strong id="missing_model_name"></strong>.
        {{ lang._('The detection daemon will not start until a valid model is selected.') }}
    </div>
    <div class="col-md-12">
        <h3>{{ lang._('Models') }}</h3>
        <p class="text-muted">{{ lang._('Models are read from /var/db/aidetection/models: one ONNX file and one JSON manifest per model, exported by ics-ai/src/export_onnx.py. Each ONNX file holds the whole decision function (feature scaling, model, threshold) and runs without onnxruntime. INVALID models are listed with the reason and cannot be selected. Test F1 and FPR are measured on the held-out test split.') }}</p>
        <table id="grid-models" class="table table-condensed table-hover table-striped table-responsive">
            <thead>
            <tr>
                <th data-column-id="id" data-type="string" data-identifier="true">{{ lang._('ID') }}</th>
                <th data-column-id="name" data-type="string">{{ lang._('Name') }}</th>
                <th data-column-id="version" data-type="string" data-width="6em">{{ lang._('Version') }}</th>
                <th data-column-id="task" data-type="string" data-width="7em">{{ lang._('Task') }}</th>
                <th data-column-id="approach" data-type="string" data-width="7em">{{ lang._('Approach') }}</th>
                <th data-column-id="algorithm" data-type="string" data-width="9em" data-visible="false">{{ lang._('Algorithm') }}</th>
                <th data-column-id="classes" data-type="numeric" data-width="6em">{{ lang._('Classes') }}</th>
                <th data-column-id="f1" data-formatter="percent" data-type="numeric" data-width="7em">{{ lang._('Test F1') }}</th>
                <th data-column-id="fpr" data-formatter="percent" data-type="numeric" data-width="7em">{{ lang._('Test FPR') }}</th>
                <th data-column-id="status" data-formatter="status">{{ lang._('Status') }}</th>
                <th data-column-id="info" data-formatter="info" data-sortable="false" data-width="5em">{{ lang._('Details') }}</th>
            </tr>
            </thead>
            <tbody></tbody>
        </table>
    </div>
    {{ partial("layout_partials/base_form", ['fields': generalForm, 'id': 'frm_general']) }}
    <div class="col-md-12">
        <h3>{{ lang._('Session') }}</h3>
        <table class="table table-condensed table-striped" style="max-width: 900px">
            <tr><td style="width: 22%">{{ lang._('State') }}</td><td><span id="session_state" class="label label-default">-</span></td></tr>
            <tr><td>{{ lang._('Model') }}</td><td id="session_model">-</td></tr>
            <tr><td>{{ lang._('Interface') }}</td><td id="session_interface">-</td></tr>
            <tr><td>{{ lang._('Flow window') }}</td><td id="session_flow_interval">-</td></tr>
            <tr><td>{{ lang._('Started') }}</td><td id="session_started">-</td></tr>
            <tr><td>{{ lang._('Packets captured') }}</td><td id="session_packets">0</td></tr>
            <tr><td>{{ lang._('Flows classified') }}</td><td id="session_flows">0</td></tr>
            <tr><td>{{ lang._('Anomalous flows') }}</td><td id="session_anomalies">0</td></tr>
            <tr style="display:none"><td>{{ lang._('Last error') }}</td><td class="text-danger" id="session_error"></td></tr>
        </table>
    </div>
</div>

{{ partial('layout_partials/base_apply_button', {'data_endpoint': '/api/aidetection/service/reconfigure', 'data_service_widget': 'aidetection'}) }}
