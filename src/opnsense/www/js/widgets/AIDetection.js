export default class AIDetection extends BaseTableWidget {
    constructor() {
        super();
        this.recent = [];
        this.maxRecent = 5;
    }

    getGridOptions() {
        return {
            sizeToContent: 650
        };
    }

    getMarkup() {
        const $summary = this.createTable('aidetection-summary', {headerPosition: 'left'});
        const $recent = this.createTable('aidetection-recent', {
            headerPosition: 'top',
            headers: [this.translations.time, this.translations.source, this.translations.label]
        });
        return $('<div></div>').append($summary).append($('<div style="margin-top: 10px"></div>').append($recent));
    }

    esc(value) {
        return $('<div/>').text(value === null || value === undefined ? '' : String(value)).html();
    }

    render(status, packets, anomalies, perClass) {
        const colors = {RUNNING: 'success', STARTING: 'info', STOPPING: 'warning', ERROR: 'danger'};
        const state = status.state || 'STOPPED';
        const rows = [
            [this.translations.state, `<span class="label label-${colors[state] || 'default'}">${this.esc(state)}</span>`],
            [this.translations.model, this.esc(status.model_id || '-')],
            [this.translations.packets, this.esc(packets || 0)],
            [this.translations.anomalies, this.esc(anomalies || 0)]
        ];
        (perClass || []).filter(c => c.count > 0 && c.label_id !== 0).forEach(c => {
            rows.push([this.esc(c.label), this.esc(c.count)]);
        });
        if (status.error) {
            rows.push([this.translations.error, `<span class="text-danger">${this.esc(status.error)}</span>`]);
        }
        this.updateTable('aidetection-summary', rows);

        const recentRows = this.recent.map(r => [
            this.esc(new Date(r.ts * 1000).toLocaleTimeString()),
            this.esc(`${r.src_ip}:${r.src_port}`),
            `<span class="label label-danger">${this.esc(r.label)}</span>`
        ]);
        if (recentRows.length === 0) {
            recentRows.push(['', this.translations.noanomalies, '']);
        }
        this.updateTable('aidetection-recent', recentRows);
    }

    async onMarkupRendered() {
        const data = await this.ajaxCall(`/api/aidetection/results/${'stats'}`);
        this.recent = (data.recent || []).slice(0, this.maxRecent);
        this.render(data.status || {}, data.packets, data.anomalies, data.per_class);

        super.openEventSource(`/api/aidetection/results/${'stream'}`, (event) => {
            if (!event) {
                super.closeEventSource();
                return;
            }
            const msg = JSON.parse(event.data);
            const fresh = (msg.rows || []).filter(r => r.is_anomaly).reverse();
            if (fresh.length) {
                this.recent = fresh.concat(this.recent).slice(0, this.maxRecent);
            }
            this.render(msg.status || {}, msg.packets, msg.anomalies, msg.per_class);
        });
    }
}
