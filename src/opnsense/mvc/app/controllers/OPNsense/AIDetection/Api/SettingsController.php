<?php

namespace OPNsense\AIDetection\Api;

use OPNsense\Base\ApiMutableModelControllerBase;

class SettingsController extends ApiMutableModelControllerBase
{
    protected static $internalModelName = 'aidetection';
    protected static $internalModelClass = 'OPNsense\AIDetection\AIDetection';
}
