<?php

namespace OPNsense\AIDetection\Api;

use OPNsense\Base\ApiMutableServiceControllerBase;
use OPNsense\Core\Backend;

class ServiceController extends ApiMutableServiceControllerBase
{
    protected static $internalServiceClass = '\OPNsense\AIDetection\AIDetection';
    protected static $internalServiceTemplate = 'OPNsense/AIDetection';
    protected static $internalServiceEnabled = 'general.enabled';
    protected static $internalServiceName = 'aidetection';

    /**
     * every reconfigure starts a new detection session (stop + start), never a reload
     */
    protected function reconfigureForceRestart()
    {
        return 1;
    }

    /**
     * detailed session state (STOPPED, STARTING, RUNNING, STOPPING, ERROR) from status.json
     * plus whether the configured model is still available (VALID) in the model directory
     */
    public function sessionAction()
    {
        $backend = new Backend();
        $result = json_decode($backend->configdRun('aidetection session'), true);
        if (!is_array($result)) {
            $result = ['state' => 'UNKNOWN'];
        }
        $configured = (string)$this->getModel()->general->model;
        $available = json_decode($backend->configdRun('aidetection list models'), true);
        $result['configured_model'] = $configured;
        $result['model_available'] = $configured !== '' && is_array($available) && isset($available[$configured]);
        $result['enabled'] = (string)$this->getModel()->general->enabled == '1';
        return $result;
    }
}
