<?php

namespace OPNsense\AIDetection\Api;

use OPNsense\Base\ApiControllerBase;
use OPNsense\Core\Backend;

class ResultsController extends ApiControllerBase
{
    private function decode($response, $default)
    {
        $data = json_decode($response, true);
        return is_array($data) ? $data : $default;
    }

    /**
     * paged table of anomalous flows only, paging/sorting/filtering is done in SQLite (query_results.py)
     */
    public function searchAction()
    {
        $empty = ['rows' => [], 'total' => 0, 'rowCount' => 0, 'current' => 1];
        if (!$this->request->isPost()) {
            return $empty;
        }
        $sortField = 'id';
        $sortOrder = 'desc';
        $sort = $this->request->getPost('sort');
        if (is_array($sort) && !empty($sort)) {
            $sortField = (string)array_keys($sort)[0];
            $sortOrder = $sort[$sortField] == 'asc' ? 'asc' : 'desc';
        }
        $params = [
            (string)$this->request->getPost('session', null, ''),
            (string)$this->request->getPost('label', null, ''),
            '1',
            (string)$this->request->getPost('searchPhrase', null, ''),
            (string)$this->request->getPost('current', 'int', 1),
            (string)$this->request->getPost('rowCount', 'int', 50),
            $sortField,
            $sortOrder,
        ];
        return $this->decode((new Backend())->configdpRun('aidetection query results', $params), $empty);
    }

    public function statsAction()
    {
        $session = (string)$this->request->get('session', null, '');
        return $this->decode(
            (new Backend())->configdpRun('aidetection query stats', [$session]),
            ['packets' => 0, 'flows' => 0, 'anomalies' => 0, 'per_class' => [], 'recent' => []]
        );
    }

    public function sessionsAction()
    {
        return $this->decode((new Backend())->configdRun('aidetection query sessions'), ['rows' => []]);
    }

    public function streamAction()
    {
        return $this->configdStream(
            'aidetection stream',
            ['2'],
            [
                'Content-Type: text/event-stream',
                'Cache-Control: no-cache'
            ]
        );
    }
}
