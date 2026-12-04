param(
    [string]$OutputDir = 'D:\codex\downloads\RingoVPet-Standalone',
    [string]$Dotnet = 'dotnet',
    [switch]$Launch
)

$ErrorActionPreference = 'Stop'
$commit = '3a38e49029f153566280196122b3703056e1b22c'
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
$cache = Join-Path (Split-Path -Parent $output) ".ringo-vpet-$commit"
$archive = Join-Path $cache 'source.zip'
$source = Join-Path $cache "VPet-$commit"
$app = Join-Path $source 'VPet-Simulator.Windows'
$project = Join-Path $app 'VPet-Simulator.Windows.csproj'

if (Test-Path -LiteralPath $output) {
    throw "Choose a new output directory. This path already exists: $output"
}
$sdkVersion = & $Dotnet --version
if ($LASTEXITCODE -ne 0 -or $sdkVersion -notmatch '^10\.') {
    throw 'Specify a .NET 10 SDK with -Dotnet.'
}
New-Item -ItemType Directory -Force -Path $cache | Out-Null
if (-not (Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -UseBasicParsing "https://codeload.github.com/LorisYounger/VPet/zip/$commit" -OutFile "$archive.partial"
    Move-Item -LiteralPath "$archive.partial" -Destination $archive
}
if (-not (Test-Path -LiteralPath $source)) {
    $extract = Join-Path $cache ([guid]::NewGuid().ToString())
    Expand-Archive -LiteralPath $archive -DestinationPath $extract
    Move-Item -LiteralPath (Join-Path $extract "VPet-$commit") -Destination $source
    Remove-Item -LiteralPath $extract
}

# Register the bridge through VPet's own plugin lifecycle in the standalone build.
$windowFile = Join-Path $app 'MainWindow.xaml.cs'
$windowSource = [IO.File]::ReadAllText($windowFile)
$registration = 'Plugins.Add(new global::RingoVPet.RingoPlugin(this));'
if (-not $windowSource.Contains($registration)) {
    $steamInit = [regex]::new('(?ms)^([ \t]*)try\s*\{\s*#if DEMO\s*SteamClient\.Init\(2293870, true\);.*?catch\s*\{\s*IsSteamUser = false;\s*\}')
    if ($steamInit.Matches($windowSource).Count -ne 1) {
        throw 'The pinned VPet source did not match the standalone patch.'
    }
    $windowSource = $steamInit.Replace($windowSource, {
        param($match)
        $indent = $match.Groups[1].Value
        "${indent}// RingoVPet standalone build: skip Steam initialization.`n${indent}IsSteamUser = false;`n${indent}$registration"
    })
    [IO.File]::WriteAllText($windowFile, $windowSource)
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'RingoPlugin.cs') -Destination $app -Force

$staging = Join-Path $cache ([guid]::NewGuid().ToString())
$pet = Join-Path $staging 'VPet-Simulator.Windows.exe'
& $Dotnet publish $project -c Release -p:Platform=x64 -r win-x64 --self-contained true -o $staging
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $pet)) {
    throw 'VPet build failed.'
}
Copy-Item -LiteralPath (Join-Path $app 'mod') -Destination $staging -Recurse
$gameAssets = Join-Path $app 'GameAssets'
if (Test-Path -LiteralPath $gameAssets) {
    Copy-Item -LiteralPath $gameAssets -Destination $staging -Recurse
}
Copy-Item -LiteralPath (Join-Path $source 'LICENSE') -Destination (Join-Path $staging 'VPet-LICENSE.txt')
Copy-Item -LiteralPath (Join-Path $source 'README.md') -Destination (Join-Path $staging 'VPet-SOURCE-and-ASSET-LICENSE.md')
"VPet source: https://github.com/LorisYounger/VPet/tree/$commit
RingoVPet changes: removed Steam initialization and registered the built-in Ringo command bridge." |
    Set-Content -LiteralPath (Join-Path $staging 'RingoVPet-BUILD.txt') -Encoding UTF8
Move-Item -LiteralPath $staging -Destination $output

$exe = Join-Path $output 'VPet-Simulator.Windows.exe'
Write-Host "VPet is ready: $exe"
if ($Launch) { Start-Process -FilePath $exe -WorkingDirectory $output }
