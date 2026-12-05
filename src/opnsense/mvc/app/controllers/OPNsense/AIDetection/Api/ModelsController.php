<?php

namespace OPNsense\AIDetection\Api;

use OPNsense\Base\ApiControllerBase;
use OPNsense\Core\Backend;

class ModelsController extends ApiControllerBase
{
    private function listModels()
    {
        $data = json_decode((new Backend())->configdRun('aidetection list models details'), true);
        return is_array($data) ? $data : [];
    }

    public function searchAction()
    {
        $records = [];
        foreach ($this->listModels() as $model) {
            $metrics = is_array($model['metrics'] ?? null) ? $model['metrics'] : [];
            $records[] = [
                'id' => $model['id'],
                'name' => $model['name'],
                'version' => $model['version'],
                'task' => $model['task'],
                'approach' => $model['approach'],
                'algorithm' => $model['algorithm'] ?? '',
                'classes' => count($model['classes'] ?? []),
                'f1' => isset($metrics['test_f1_all']) ? round(100 * $metrics['test_f1_all'], 2) : null,
                'fpr' => isset($metrics['test_fpr_all']) ? round(100 * $metrics['test_fpr_all'], 3) : null,
                'status' => $model['status'],
                'errors' => implode('; ', $model['errors'] ?? []),
            ];
        }
        return $this->searchRecordsetBase($records, null, 'id');
    }

    public function getAction($id = null)
    {
        foreach ($this->listModels() as $model) {
            if ($model['id'] === $id) {
                return $model;
            }
        }
        return ['status' => 'failed', 'message' => gettext('Model not found')];
    }
}
