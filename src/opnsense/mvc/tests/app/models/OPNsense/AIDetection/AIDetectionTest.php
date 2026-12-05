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
        $this->assertEquals('', (string)$mdl->general->capture_filter);
        $this->assertEquals('0', (string)$mdl->general->log_normal);
        $this->assertEquals('200000', (string)$mdl->general->retention);
        $this->assertEquals('', (string)$mdl->general->flow_interval);
        $this->assertEquals([], $this->invalidFields($mdl));
    }

    public function testFlowIntervalBounds()
    {
        $mdl = new AIDetection();
        foreach (['', '1', '50', '500', '60000'] as $ok) {
            $mdl->general->flow_interval = $ok;
            $this->assertNotContains('general.flow_interval', $this->invalidFields($mdl), $ok);
        }
        foreach (['0', '-50', '60001', '0.5', 'abc'] as $bad) {
            $mdl->general->flow_interval = $bad;
            $this->assertContains('general.flow_interval', $this->invalidFields($mdl), $bad);
        }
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

    public function testRetentionBounds()
    {
        $mdl = new AIDetection();
        $mdl->general->retention = '10';
        $this->assertContains('general.retention', $this->invalidFields($mdl));
        $mdl->general->retention = '1000';
        $this->assertNotContains('general.retention', $this->invalidFields($mdl));
    }

    public function testCaptureFilter()
    {
        $mdl = new AIDetection();
        foreach (['', 'not host 192.168.10.1', '(arp or ip) and not port 22', 'ether src 90:8d:6e:c9:9d:d8'] as $ok) {
            $mdl->general->capture_filter = $ok;
            $this->assertNotContains('general.capture_filter', $this->invalidFields($mdl), $ok);
        }
        foreach (["ip
port 22", 'ip; reboot', 'host `id`', str_repeat('a', 513)] as $bad) {
            $mdl->general->capture_filter = $bad;
            $this->assertContains('general.capture_filter', $this->invalidFields($mdl), $bad);
        }
    }
}
