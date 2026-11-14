<?php

namespace OPNsense\AIDetection;

class IndexController extends \OPNsense\Base\IndexController
{
    public function indexAction()
    {
        $this->view->pick('OPNsense/AIDetection/index');
        $this->view->generalForm = $this->getForm('general');
    }
}
