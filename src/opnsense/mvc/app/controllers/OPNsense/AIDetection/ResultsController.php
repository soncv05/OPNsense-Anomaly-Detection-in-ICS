<?php

namespace OPNsense\AIDetection;

class ResultsController extends \OPNsense\Base\IndexController
{
    public function indexAction()
    {
        $this->view->pick('OPNsense/AIDetection/results');
    }
}
