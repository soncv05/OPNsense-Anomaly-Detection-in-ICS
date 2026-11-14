<?php

function aidetection_enabled()
{
    $mdl = new \OPNsense\AIDetection\AIDetection();
    return (string)$mdl->general->enabled == '1';
}

function aidetection_services()
{
    $services = [];

    if (!aidetection_enabled()) {
        return $services;
    }

    $services[] = [
        'description' => gettext('AI Detection'),
        'configd' => [
            'restart' => ['aidetection restart'],
            'start' => ['aidetection start'],
            'stop' => ['aidetection stop'],
        ],
        'pidfile' => '/var/run/aidetection.pid',
        'name' => 'aidetection',
    ];

    return $services;
}
