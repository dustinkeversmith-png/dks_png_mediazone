# Downloads the caption models (native tools only: curl + tar), pinned by
# URL and SHA-256. Rerunning skips models that are already present.
#
#   models/parakeet-tdt-110m/   batch captions: NVIDIA Parakeet TDT 110M, 36k hours of
#                               multi-domain English, punctuation + casing. INT8 encoder,
#                               131 MB. -Pack (after building captions.exe) replaces it with
#                               a 73 MB 5-bit one: same speed, about 0.2 points more WER
#   models/silero-vad/          Silero VAD v5 (MIT) for segmentation and hallucination filtering
#   models/nemo-streaming-480ms/ live captions: NeMo cache-aware streaming FastConformer (INT8),
#                               multi-domain English, 560 ms chunks
#   (models/librispeech, the older streaming Zipformer2, is optional: fetch_streaming_asr.py)
#
# Usage (repository root): ./src/captions/models/int8_zip/scripts/fetch_models.ps1 [-Live1040] [-Pack]
param([switch]$Live1040, [switch]$Pack)
$ErrorActionPreference = 'Stop'
$models = Join-Path (Split-Path -Parent $PSScriptRoot) 'models'

function Get-Verified([string]$url, [string]$sha256, [string]$out) {
    curl.exe -sL --fail -o $out $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    $actual = (Get-FileHash -Algorithm SHA256 $out).Hash
    if ($actual -ne $sha256) {
        Remove-Item -LiteralPath $out -Force
        throw "Checksum mismatch for $url`n  expected $sha256`n  actual   $actual"
    }
}

# Parakeet TDT 110M, sherpa-onnx INT8 export (CC-BY-4.0, NVIDIA).
$parakeet = Join-Path $models 'parakeet-tdt-110m'
$packed = Join-Path $parakeet 'encoder.int5.pack'
$int8 = Join-Path $parakeet 'encoder.int8.onnx'
if (!(Test-Path $packed) -and !(Test-Path $int8)) {
    $name = 'sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8'
    $archive = Join-Path $env:TEMP "$name.tar.bz2"
    Get-Verified "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name.tar.bz2" `
        'F628312E9FDF8686374CB01A69425C41732529D540860311F16F37CBC32CFE9B' $archive
    tar -xjf $archive -C $models
    if ($LASTEXITCODE -ne 0) { throw "Extracting $archive failed" }
    Remove-Item -LiteralPath $archive -Force
    if (Test-Path $parakeet) { Remove-Item -LiteralPath $parakeet -Recurse -Force }
    Rename-Item (Join-Path $models $name) 'parakeet-tdt-110m'
    Write-Host "Parakeet TDT 110M -> $parakeet"
} else { Write-Host "Parakeet TDT 110M present" }
$captions = Join-Path $PSScriptRoot '../../../../../build/bin/Release/captions.exe'
if ($Pack -and !(Test-Path $packed)) {
    if (Test-Path $captions) {
        & $captions --pack-model $parakeet
        if ($LASTEXITCODE -ne 0 -or !(Test-Path $packed)) { throw 'Packing the encoder failed; the INT8 encoder is kept and still works' }
    } else { throw 'Build the captions target first; -Pack uses captions.exe' }
}
if ($Pack -and (Test-Path $int8)) {
    Remove-Item -LiteralPath $int8 -Force
    Get-ChildItem (Join-Path $parakeet '.ort-cache') -Filter 'encoder.int8.*' -ErrorAction SilentlyContinue | Remove-Item -Force
}

# Silero VAD v5 ONNX, pinned to an onnx-community/silero-vad revision.
$vad = Join-Path $models 'silero-vad'
if (!(Test-Path (Join-Path $vad 'silero_vad.onnx'))) {
    New-Item -ItemType Directory -Force $vad | Out-Null
    $rev = 'e71cae966052b992a7eca6b17738916ce0eca4ec'
    Get-Verified "https://huggingface.co/onnx-community/silero-vad/resolve/$rev/onnx/model.onnx" `
        'A4A068CD6CF1EA8355B84327595838CA748EC29A25BC91FC82E6C299CCDC5808' (Join-Path $vad 'silero_vad.onnx')
    curl.exe -sL --fail -o (Join-Path $vad 'LICENSE') "https://huggingface.co/onnx-community/silero-vad/resolve/$rev/LICENSE"
    Write-Host "Silero VAD -> $vad"
} else { Write-Host "Silero VAD present" }

# NeMo cache-aware streaming FastConformer (stt_en_fastconformer_hybrid_large_streaming_480ms,
# NVIDIA, CC-BY-4.0), sherpa-onnx INT8 export, pinned to a Hugging Face revision.
$live = Join-Path $models 'nemo-streaming-480ms'
if (!(Test-Path (Join-Path $live 'tokens.txt'))) {
    New-Item -ItemType Directory -Force $live | Out-Null
    $repo = 'csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms-int8'
    $rev = 'df8ed95e44a70924450381e610770f9d656d1e15'
    $files = @{
        'encoder.int8.onnx' = '100C5616929A131B5B3C8C8AB0D83AABA2CDCAE163ACD8D190B4E5FFA5F7D051'
        'decoder.int8.onnx' = '4F04431988472F8C7B815F942AA6901976929C9E22353029681FCDB262DA0164'
        'joiner.int8.onnx'  = 'D2D8E7290A6A8245A83ED211AA0DD8CDF8EFFB8A7C64FE392399561111B52F30'
        'tokens.txt'        = '618DC110FC2213886B52E063FF42329BBDF37A266CA7705184090FA5F39F3131'
    }
    foreach ($f in $files.Keys) {
        Get-Verified "https://huggingface.co/$repo/resolve/$rev/$f" $files[$f] (Join-Path $live $f)
    }
    Write-Host "NeMo streaming FastConformer -> $live"
} else { Write-Host "NeMo streaming FastConformer present" }

# Optional (-Live1040): the 1040 ms-lookahead variant of the same model, for
# `--live-model 1040ms` (first words ~1.1 s instead of ~0.6 s, more accurate).
if ($Live1040) {
    $long = Join-Path $models 'nemo-streaming-1040ms'
    if (!(Test-Path (Join-Path $long 'tokens.txt'))) {
        New-Item -ItemType Directory -Force $long | Out-Null
        $repo = 'csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-1040ms-int8'
        $rev = '8fa6b38d75fcaff6ecbf94f52f2e0e0b7395da22'
        $files = @{
            'encoder.int8.onnx' = 'D6E9D453B71556EF03BF80DEF322A403E406625BE3F648F5FF6743A40A071686'
            'decoder.int8.onnx' = '1324C145C9695E92F6377D24DAADB8881B4FA5706BF580461D1A571A6DEE4862'
            'joiner.int8.onnx'  = 'A9861A0B32AA8A2DE65D882E2A3607B531D6FFA0B77F92A9CC3261930437F2FC'
            'tokens.txt'        = '618DC110FC2213886B52E063FF42329BBDF37A266CA7705184090FA5F39F3131'
        }
        foreach ($f in $files.Keys) {
            Get-Verified "https://huggingface.co/$repo/resolve/$rev/$f" $files[$f] (Join-Path $long $f)
        }
        Write-Host "NeMo streaming FastConformer 1040 ms -> $long"
    } else { Write-Host "NeMo streaming FastConformer 1040 ms present" }
}
