param([string]$Exe = './build/Release/pathtracer.exe')
$ErrorActionPreference = 'Stop'
$previous = $env:CS184_RENDERER
$filmSettings = @(Get-ChildItem Env:CS184_FILM_*)
$dir = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    # The Lambertian and bunny fixtures have no thin-film spheres.
    foreach ($setting in $filmSettings) {
        [Environment]::SetEnvironmentVariable($setting.Name, $null, 'Process')
    }
    foreach ($name in 'CBspheres_lambertian','CBspheres_thinfilm','CBbunny') {
        $env:CS184_RENDERER = if ($name -eq 'CBspheres_thinfilm') {'spectral'} else {'cuda'}
        $image = Join-Path $dir "$name.png"
        $log = & $Exe -s 8 -l 2 -m 4 -r 128 128 -f $image "dae/sky/$name.dae"
        if ($LASTEXITCODE -or !($log -match '\[CUDA\].*ms tracing') -or
            !(Test-Path $image) -or (Get-Item $image).Length -lt 512) {
            throw "CUDA smoke test failed for $name. See $dir"
        }
        $log | Select-String 'ms tracing'
    }
    Write-Host "Smoke test images saved to $dir"
} finally {
    foreach ($setting in $filmSettings) {
        [Environment]::SetEnvironmentVariable($setting.Name, $setting.Value, 'Process')
    }
    $env:CS184_RENDERER = $previous
}
