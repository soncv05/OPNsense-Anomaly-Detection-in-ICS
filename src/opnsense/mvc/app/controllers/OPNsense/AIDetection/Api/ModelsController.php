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
                'classes' => count($model['classes'] ?? []),
                'accuracy' => isset($metrics['test_acc']) ? round(100 * $metrics['test_acc'], 2) : null,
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
