<?php

namespace OPNsense\AIDetection;

class ModelsController extends \OPNsense\Base\IndexController
{
    public function indexAction()
    {
        $this->view->pick('OPNsense/AIDetection/models');
    }
}
