<?php

namespace tests\OPNsense\AIDetection;

use OPNsense\AIDetection\AIDetection;
use OPNsense\Core\AppConfig;
use OPNsense\Core\Config;

class AIDetectionTest extends \PHPUnit\Framework\TestCase
{
    public static function setUpBeforeClass(): void
    {
        (new AppConfig())->update('application.configDir', __DIR__ . '/AIDetectionConfig');
        Config::getInstance()->forceReload();
    }

    private function invalidFields(AIDetection $mdl)
    {
        $fields = [];
        foreach ($mdl->performValidation() as $msg) {
            $fields[] = $msg->getField();
        }
        return $fields;
    }

    public function testDefaults()
    {
        $mdl = new AIDetection();
        $this->assertEquals('0', (string)$mdl->general->enabled);
        $this->assertEquals('502', (string)$mdl->general->port);
        $this->assertEquals('0', (string)$mdl->general->log_normal);
        $this->assertEquals('200000', (string)$mdl->general->retention);
        $this->assertEquals([], $this->invalidFields($mdl));
    }

    public function testModelAndInterfaceRequiredWhenEnabled()
    {
        $mdl = new AIDetection();
        $mdl->general->enabled = '1';
        $fields = $this->invalidFields($mdl);
        $this->assertContains('general.model', $fields);
        $this->assertContains('general.interface', $fields);
    }

    public function testUnknownModelRejected()
    {
        $mdl = new AIDetection();
        $mdl->general->model = 'model_that_does_not_exist';
        $this->assertContains('general.model', $this->invalidFields($mdl));
    }

    public function testInterfaceMustBeAssigned()
    {
        $mdl = new AIDetection();
        $mdl->general->interface = 'lan';
        $this->assertNotContains('general.interface', $this->invalidFields($mdl));
        $mdl->general->interface = 'opt99';
        $this->assertContains('general.interface', $this->invalidFields($mdl));
    }

    public function testRetentionAndPortBounds()
    {
        $mdl = new AIDetection();
        $mdl->general->retention = '10';
        $mdl->general->port = '70000';
        $fields = $this->invalidFields($mdl);
        $this->assertContains('general.retention', $fields);
        $this->assertContains('general.port', $fields);
    }
}
