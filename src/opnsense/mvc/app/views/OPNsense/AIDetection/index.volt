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
            $('#session_packets').text(data.packets || 0);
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
    {{ partial("layout_partials/base_form", ['fields': generalForm, 'id': 'frm_general']) }}
    <div class="col-md-12">
        <h3>{{ lang._('Session') }}</h3>
        <table class="table table-condensed table-striped" style="max-width: 900px">
            <tr><td style="width: 22%">{{ lang._('State') }}</td><td><span id="session_state" class="label label-default">-</span></td></tr>
            <tr><td>{{ lang._('Model') }}</td><td id="session_model">-</td></tr>
            <tr><td>{{ lang._('Interface') }}</td><td id="session_interface">-</td></tr>
            <tr><td>{{ lang._('Started') }}</td><td id="session_started">-</td></tr>
            <tr><td>{{ lang._('Packets classified') }}</td><td id="session_packets">0</td></tr>
            <tr><td>{{ lang._('Anomalies') }}</td><td id="session_anomalies">0</td></tr>
            <tr style="display:none"><td>{{ lang._('Last error') }}</td><td class="text-danger" id="session_error"></td></tr>
        </table>
    </div>
</div>

{{ partial('layout_partials/base_apply_button', {'data_endpoint': '/api/aidetection/service/reconfigure', 'data_service_widget': 'aidetection'}) }}
