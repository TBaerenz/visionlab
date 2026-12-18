$ErrorActionPreference = "Stop"

$TfjsVersion = "4.22.0"
$MobilenetVersion = "2.1.1"
$ModelBaseUrl = "https://tfhub.dev/google/imagenet/mobilenet_v2_050_224/classification/2"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VendorDir = Join-Path $RootDir "vendor"
$ModelDir = Join-Path $RootDir "models\mobilenet"

New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null
New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null

Write-Host "Lade TensorFlow.js ($TfjsVersion, ES2017 ohne eval/Function) herunter..."
Invoke-WebRequest -Uri "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@$TfjsVersion/dist/tf.es2017.min.js" `
  -OutFile (Join-Path $VendorDir "tf.min.js")

Write-Host "Lade MobileNet-Wrapper ($MobilenetVersion) herunter..."
Invoke-WebRequest -Uri "https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@$MobilenetVersion/dist/mobilenet.min.js" `
  -OutFile (Join-Path $VendorDir "mobilenet.min.js")

Write-Host "Lade MobileNetV2 (alpha 0.5) model.json herunter..."
$ModelJsonPath = Join-Path $ModelDir "model.json"
Invoke-WebRequest -Uri "$ModelBaseUrl/model.json?tfjs-format=file" `
  -Headers @{ "User-Agent" = "Mozilla/5.0" } `
  -OutFile $ModelJsonPath

$Manifest = Get-Content -Raw -Path $ModelJsonPath | ConvertFrom-Json
$Shards = @()
foreach ($Group in $Manifest.weightsManifest) {
  foreach ($Path in $Group.paths) {
    if ($Shards -notcontains $Path) {
      $Shards += $Path
    }
  }
}

if ($Shards.Count -eq 0) {
  throw "Fehler: Keine Weight-Shards in model.json gefunden."
}

foreach ($Shard in $Shards) {
  Write-Host "Lade Weight-Shard $Shard..."
  Invoke-WebRequest -Uri "$ModelBaseUrl/$Shard?tfjs-format=file" `
    -Headers @{ "User-Agent" = "Mozilla/5.0" } `
    -OutFile (Join-Path $ModelDir $Shard)
}

Write-Host "Fertig! Alle lokalen Assets liegen in .\vendor\ und .\models\mobilenet\."
