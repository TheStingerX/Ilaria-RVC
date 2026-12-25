# Ilaria RVC Changelog

## 1.1 Beta

- Introduced the purple interface, pink buttons, artwork, favicon, Ko-fi link, and collapsible Training and Inference Settings.

- Numbered the training steps and added progress logs, cumulative steps, estimated finish, and expanded setting ranges.

- Added drag-and-drop inference, the pitch slider, alphabetical voice selection, and automatic index matching.

- Added local and Hugging Face model importing, compatible model merging, and the English Glossary. Fixed Protect values and audio error reporting.

## 1.2.0

- Added the first built-in updater in Other. It checks for releases, verifies downloads, creates backups, restarts the application, and can recover from failed installation.

- Added FP32/FP16 training selection and training performance improvements.

- Added Model information and a hidden artwork tab, cleaned up CMD startup output, and made Single and Batch Inference results easier to read.

## 1.3.0

- Validated automatic updates from 1.2 and showed the installed version in the CMD startup summary.

- Prepared a smaller full Windows release without personal models, datasets, indexes, or UVR files.

## 1.4.0

- Added training previews that convert the same short clip at chosen epoch intervals and keep prior outputs for comparison.

- Added Stop and save, preserving resumable training state and cumulative steps.

- Added Dataset checker for long silences, possible clipping, unreadable audio, and inconsistent levels. Documented it and Training previews in Glossary.

## 1.5.0

- Added drag-and-drop dataset audio and ZIP import directly into datasets. Added Manage datasets and moved Speaker ID below the dataset controls.

- Added the PC training advisor in Other, with hardware-based suggestions. Save frequency defaults to 100 in Training and the advisor.

- Added optional desktop and sound alerts for training completion and errors, a test button, and Ilaria's notification icon.

- Improved contrast, spacing, and borders across Training, Inference, Other, and Glossary.

## 1.5.1

- Process Data now reports a clear error when the dataset path is missing, invalid, empty or contains no nonempty supported audio files directly inside it. No preprocessing job starts in these cases.

- Process Data reports an error if a dataset import is still running; the Glossary explains the dataset checks.

- Renamed Updates to Update Ilaria RVC and added a closed All changes so far section with a concise, deduplicated feature history.

## 1.5.2

- Clearer duplicate-launch message: identifies the installation folder and, when available, the existing launcher PID and Web UI address.

- Explains that closing a browser tab does not stop Ilaria RVC, how to reopen the existing UI, and how to restart without interrupting unsaved training.

- Launcher diagnostics distinguish other lock access errors from an already-running instance; duplicate launches do not stop the original program.

- All four training steps now show a short missing-dataset error before starting; Feature Extraction also checks that Process Data has produced audio.

## 1.6.0

- Training queue: save separate datasets/settings and prepare/train multiple models one after another, with pause, retry and persistent job history.

- Vocoder selection: HiFi-GAN or RefineGAN; this build supports RefineGAN with RVC v2, 32 kHz and Pitch Guidance.

- Embedder Model selection: contentvec or spin-v2, with consistent feature extraction, inference, preview and export metadata.

- Exact cumulative Total Steps targets alongside Epochs, including partial-epoch save/resume and step-based ETA.

- Silent training files slider from 0 to 10, default 2, and selectable Auto/Faiss/KMeans index creation.

- One compact pretrained selector chooses G and D together, with conditional compatible controls and preserved queued pairs.

- Dedicated Hugging Face pretrained downloader plus 35 alphabetical recommended variants with explicit sample rates and exact G/D links.

- Faster pretrained downloads: simultaneous G/D transfers in 16 MiB blocks, independent of UI polling, with speed shown.

- Swift, Beatrice and Parselmouth pitch extraction added to training, single/batch inference and previews; RMVPE remains default.

- Export model ZIP packages only a selected .pth and optional .index; Model information now reads matching FAISS index details.

- Automatic support-folder migration through the existing updater, with verified installation, restart, backup and rollback.

- Clearer spacing, conditional controls and expanded English Glossary; fixed recommended-download percentage formatting and pretrained path handling.

## 1.7.0

Text to speech in Inference

• Open TTS after Single and Batch Inference. Type text or import a UTF-8 .txt file.

• Microsoft Edge’s online engine includes a catalog of 322 voices at launch. Filter by language using names such as Italian and English, or refresh the catalog. Edge sends the text to Microsoft for synthesis.

• Windows voices can generate speech offline using the desktop voices installed on your PC. Both engines offer speaking rate and volume controls. Edge also supports source pitch in Hz.

• RVC conversion is enabled by default and uses the Voice Model selected above the tabs. Its settings include pitch shift, pitch extraction, speaker ID, index, sample rate, volume envelope and consonant protection.

• TTS Result and RVC Result are visible side by side, with TTS+RVC Log below. The converted audio can be downloaded as a WAV directly from its player.

Pink waveform players

• Audio input and output players now show a pink waveform when the browser can decode the file. This includes Single and Batch Inference, TTS and training previews.

• Play and pause from the waveform panel. The playhead moves smoothly and shows elapsed time and total duration. Click or drag to seek, or focus the waveform and use the arrow keys to jump by five seconds.

• Files longer than 30 minutes, larger than 64 MiB or unsupported by the waveform decoder use the browser’s standard player.

Startup and first conversion

• RMVPE loads in the background at startup and is reused during inference. Successful loading stays quiet in the console.

• On supported NVIDIA setups with sufficient free VRAM, the default voice and its embedder prepare in the background. A missing Spin-v2 embedder is downloaded only when requested by normal use.

• Optional libraries load when needed. Gradio startup telemetry is disabled. The Ilaria RVC updater remains available in Other.

• In a local RTX 4070 test with Aerylla, the Web UI became available in about 7 seconds compared with 9.2 seconds previously. After warmup, the first conversion of a one-second clip took about 2 seconds compared with 2.85 seconds. Actual times depend on the PC and the selected model.

## 1.7.1

- Suppressed the specific Windows WinError 10054 traceback during asyncio connection closure. Other connection and conversion errors remain visible.

## 1.7.2

- Fixed conversion when no retrieval index is selected.

- Single and Batch Inference results use the selected model name in the player and the WAV filename, for example Aerylla output.wav.

## 1.8.0

The CMD window is now optional

- ILARIA_RVC.bat opens the Web UI with the console hidden.
- Use ILARIA_RVC_LOGS.bat whenever you want to see the console and logs.
- Other > Reload UI restarts Ilaria RVC and reloads the browser page. It can restart during voice warmup and model loading while protecting active conversions, training and updates.
- Closing the last browser tab shuts down Ilaria RVC and its child processes as soon as the browser reports the closure. This also stops active jobs. Save or finish training first to keep your progress. A browser refresh can send the same signal, so use Reload UI to restart.

Audio Analyzer

- Open Other > Audio Analyzer, directly below Export model ZIP. Compare up to eight local files with two compact tables for file details, levels and silence.
- Inspect the waveform, spectrogram and average spectrum. Estimate pitch is enabled by default.
- Choose a time range, channel view, FFT window, frequency scale and silence threshold. The logarithmic spectrogram now starts at a frequency the selected FFT window can resolve.
- Listen to a preview in the pink player and export the analysis as CSV, JSON or a ZIP with the chart.

Model library

- Inference-ready .pth files and their added indexes share a model folder, such as models/Aerylla/.
- Inference automatically finds the model and its matching index. Training exports and the import, merge and export tools use the new library layout.
- Resumable training checkpoints and trained indexes stay in logs.

## 1.8.1

- Training completion and Test alerts play the Super Mario coin sound. Errors keep the Windows error sound.

## 1.9.0

- Added FCPE to training pitch extraction, training previews, Single and Batch Inference, and TTS. Dataset extraction runs on CPU; inference can use CUDA. RMVPE remains the default.

- Local model imports stream ZIP, PTH and INDEX files in binary, with upload and installation progress, cancellation, and duplicate checks.

- Reorganized Other into Get models, Manage voice models, Audio tools, Training tools, and Application.

- All changes so far now has detailed, expandable notes for each version, available offline.

## 1.9.1

- Fixed a training crash when reusing a Model Name with a different sample rate. Process Data and Train Pth now show the saved and selected rates before making changes. Use a new Model Name to train at a different rate.

## 1.9.2

- Added Google Drive and MEGA to the model downloader in Other. Use a public link to a ZIP, inference .pth or .index file. The downloader handles Google Drive’s large-file confirmation and verifies MEGA downloads before importing them.

## 1.9.3

- Added Split Audio, Autotune, Proposed Pitch, Clean Audio, Formant Shifting and Post-Process effects to Single and Batch Inference. Export in WAV, MP3, FLAC, OGG or M4A.
- Added Embedder Settings below Audio Processing in Single and Batch Inference. Select ContentVec, Spin, Spin-v2, Chinese, Japanese or Korean HuBERT Base, or install a custom HuBERT from a .bin and .json pair.
- Missing Spin and language HuBERT downloads start immediately when the updated program launches, before the interface loads. Each download is verified before installation.

## 2.0.0

- Added a Training Dashboard with epoch duration, cumulative steps, steps per second and loss charts.
- Dashboard metrics load in the background. Switch tabs while they load and see progress, results or errors in Dashboard status.
- Integrated TensorBoard inside the Training Dashboard, with local Start and Stop controls.
- Added 12-second Dataset Checker previews from a chosen timestamp or just before the longest silence.
- Added a copyable diagnostic report with GPU, CUDA, disk space, recent training errors and Windows 11 detection.
- Added individual downloads for Spin, Spin-v2 and the Chinese, Japanese and Korean HuBERT embedders under Other. Removed automatic embedder downloads at startup.
- Matched the Download embedders panel to the other categories and tightened category spacing.
- Renamed Reload UI to Restart Ilaria RVC.
- Reduced the Windows NVIDIA package by leaving out optional embedders, UVR5 weights, the DirectML RMVPE file, ItaIla and the bundled RVC v1 pretrained weights.

## 2.1.0

- Added the Ilaria RVC website button next to Ko-Fi.
- Added live training metrics and charts for the active model. When training is idle, select a Model Name to inspect recorded metrics.
- Fixed embedded TensorBoard startup so it waits for scalar data and refreshes charts automatically. Training writes an initial event and flushes metrics as they are recorded.

## 2.1.1

- Added a heart-styled Ilaria Docs button next to the Ilaria RVC website link.

## 2.1.2

- Standardized the header buttons as Ilaria's Ko-Fi Shop, Ilaria's RVC Website, and Ilaria's Docs.

## 2.2.0

- Added NVIDIA GeForce RTX 50-series (Blackwell) support for inference and training on Windows using PyTorch 2.7.1 and CUDA 12.8.
- The existing launcher detects Blackwell and prepares the compatible runtime on first launch. This one-time setup needs internet access and free disk space.
- The launcher verifies CUDA forward and backward execution before using the new runtime. Existing installations on other GPUs keep their current runtime.
- Updated ContentVec loading, training checkpoint resume and STFT handling for the newer PyTorch runtime.

## 2.2.1

- Added a playback volume slider to the shared waveform player for audio inputs, results and previews.

### Updated Windows package

- Bundles PyTorch 2.7.1 with CUDA 12.8. RTX 50 users can start from the usual launcher immediately after extraction, with a compatible NVIDIA driver.
- On PCs with only Maxwell, Pascal or Volta GPUs, the launcher downloads and verifies PyTorch 2.0.0 with CUDA 11.8 on first use and reuses it on subsequent starts.
- Kaggle continues to use its separate Linux runtime.

## 2.2.2

- Explicitly enabled PyTorch's restricted checkpoint loader for voice models, model tools, ONNX export, and training model weights.
- The small manual patch updates the application files. Install the refreshed full ZIP to get the updated PyTorch runtime as well.
- For a fresh Windows installation, download the full 2.2.2 ZIP, extract it to a new folder, and run `ILARIA_RVC.bat`. [Download the full 2.2.2 package](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/2.2.2/ILARIA_RVC-2.2.2.zip?download=true)
- To update, close Ilaria RVC 2.2.1, extract the patch into its folder, accept file replacement, and reopen Ilaria RVC. [Download the 2.2.2 patch](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/2.2.2/ILARIA_RVC-2.2.2-manual.zip?download=true)

- The refreshed Windows ZIP bundles Python 3.10 and PyTorch 2.10.0 with CUDA 12.8, addressing the known restricted-loader execution vulnerability. Legacy NVIDIA GPUs can download a CUDA 12.6 runtime.
- Fixed PyAV audio decoding and WAV export with the updated runtime. Preprocessing now reports progress while writing segments within a file.
- The Kaggle notebook pins PyTorch and TorchAudio 2.10.0 with CUDA 12.8.

## 2.3.0

- Added RMVPE High Register controls for high singing notes, with pitch modes, detection limits and an audio preview.
- Added ElevenLabs to TTS, with an API key field and voice selection.
- Added MRF HiFi-GAN for training and inference, plus compatible pretrained options in the download catalog.
- Expanded the pretrained downloader with 15 generator/discriminator pairs. MRF HiFi-GAN adds KLM 4.4 X1 and X2 at 40 kHz. HiFi-GAN adds AnimePretrain, Nezox and UKR at 32 kHz, RIN_E3 and Snowie at 40 kHz, Snowie V2 at 40/48 kHz, Snowie V3.1 at 32/40/48 kHz, Snowie × RIN at 40 kHz, and VocalCore and VocalCore Try3b at 48 kHz.
- Added Portuguese HuBERT Base as an optional inference embedder.
- Added custom HuBERT upload and saving directly in Training for RVC v2. The new embedder is selected automatically and carried into the exported voice model.

On the refreshed 2.2.2 build with PyTorch 2.10, open **Other → Update Ilaria RVC** and install **2.2.2.1**. After restart, check again and install **2.3.0**. The 2.2.2.1 bridge updates the installer so it can verify and install the extra files in 2.3.0.

For a fresh Windows installation or an upgrade from 2.2.1 and earlier, use the [full NVIDIA Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/2.3.0/ILARIA_RVC-2.3.0.zip?download=true). To update the refreshed 2.2.2 build, close Ilaria RVC, extract the [manual patch](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/2.3.0/ILARIA_RVC-2.3.0-manual.zip?download=true) into its installation folder, replace existing files, and reopen the app.

## 2.4.0

- Reorganized the Windows package with RUN_ILARIA_RVC.bat, RUN_ILARIA_RVC_LOGS.bat, and a root-level models folder for voice weights and indexes. Application files and the Windows runtime are under app/.
- Added English Google Colab and Lightning AI Studio notebooks alongside Kaggle.
- Training lists all optional embedders and shows where to download missing weights. ContentVec is included by default.
- Added Lyery's Legacy Core V1.5v2 pretrained pair for 32 kHz, HiFi-GAN and ContentVec, plus guidance on choosing pretrained weights and embedders.
- Repaired pip and included pywin32 in the Windows runtime. The full ZIP includes Python 3.10, PyTorch 2.10 and CUDA 12.8.

[Download the 2.4.0 Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/2.4.0/ILARIA_RVC-2.4.0.zip?download=true). Extract it to a new folder and run `RUN_ILARIA_RVC.bat`.

## 2.4.1

- Added optional Kokoro v1.0 text-to-speech with 54 voices, including Sara and Nicola in Italian. Install it from Inference → TTS → Kokoro (local) when you need it.
- Explained the requirements for Microsoft Edge, Windows voices, ElevenLabs and Kokoro in the TTS tab.
- Fixed the default RMVPE weight path and hid verbose HuBERT INFO messages while preserving warnings and errors.

Requires Ilaria RVC 2.4.0. Install from **Other → Update Ilaria RVC** when the update is available. Kokoro downloads separately and uses about 528 MB when installed.

## 2.4.2

- Fixed RMVPE inference when CUDA cuDNN rejects a GRU operation. RMVPE uses contiguous input and retries the GRU on CPU if cuDNN reports CUDNN_STATUS_NOT_SUPPORTED.

Requires Ilaria RVC 2.4.0 or later. Install from **Other → Update Ilaria RVC** when the update is available.

## 2.4.3

- Added native BF16 mixed-precision training. Auto selects it on RTX 30, 40 and 50 series when all selected GPUs support it. Kaggle T4 defaults to FP16.
- Manual FP16 and FP32 selections are remembered. Existing training keeps its saved precision unless changed explicitly. The Training Queue and PC training advisor use the new precision settings.
- BF16 training keeps feature extraction in FP32 and preserves the RVC model export format.

Requires Ilaria RVC 2.4.2.

## 2.4.4

- Removed the six Legacy Core pretrained download options from Lyery after the source files were taken down. Previously downloaded weights remain available for training.

## 2.4.5

- Added bidirectional .pth and .safetensors conversion in Other. The converter preserves RVC metadata, restores compatible external metadata, keeps the original filename and can move an inference-ready .pth into models. Inference now explains when a file lacks the voice configuration.

Update from Ilaria RVC 2.4.4 in **Other → Update Ilaria RVC**. The converter downloads Safetensors on first use if needed.

## 2.4.6

- Added KLM Vocal ContentVec as an optional download for Inference and RVC v2 Training.
- Added 43 verified KLM G/D pairs to Recommended pretrained models, with sample rates listed. Training compatibility varies by pair.

## 2.4.7

- Restored the authorized Legacy Core 1.5 V2 and 1.6 pretrained downloads at 32 kHz.
- Interrupted updates now preserve changed support files in a recovery backup and restore the previous installation so the update can be retried.

## 2.4.8

- Added Lyery's Legacy Core 1.5 pretrained pairs at 32 and 40 kHz.
- All four Legacy Core options now list HiFi-GAN and ContentVec.

## 2.5.0

- Extended RefineGAN training and inference to 40 and 44.1 kHz for RVC v2 with Pitch Guidance. The existing 32 kHz option remains available.
- Generate the 44.1 kHz mute waveform automatically. Use None to train from scratch when a pretrained pair uses a different architecture, including the tested KLM 5 40 kHz and VCTK 44.1 kHz pairs.

## 2.5.1

- Added ONNX export for pitch-guided RVC HiFi-GAN models and exact .pth restoration from ONNX files created by Ilaria RVC.
- Added an installed-model selector to Convert model weights.
- Added 49 entries from the pretrained documentation, with download-only and compatibility notes where applicable.

## 3.0.0

### Desktop app
- Added a native Windows desktop app with dedicated Training, Inference, TTS, Models, Audio Analyzer, Training Dashboard, and System pages. The classic Web UI is available from the launchers in `app/`.
- Press F11 to enter or leave full screen. Switches respond across their full surface and animate when toggled. Checked boxes show a tick.
- Opening a second EXE shows an animated dialog with Close current session, Restart Ilaria RVC, and OK. Active training still prompts before the app closes.
- The System console shows startup and model-loading details, preprocessing and feature extraction output, and a single timestamp per line. Index selection is explicit. Copy Log confirms when text reaches the clipboard.

### Training
- Batch Size defaults to 8 and supports up to 64 per GPU.
- Experimental EMA is available for step-based training and is off by default. When enabled, previews and exports use averaged generator weights, and checkpoints preserve EMA for resuming.
- Selecting 44.1 kHz enables RefineGAN with pitch guidance. The sample rate and vocoder stay compatible when either selection changes.
- Training precision can be selected directly, with Automatic based on the selected GPUs. The GPU panel lists detected devices, and Notifications has its own training tab.
- Desktop alerts are sent while the completion sound plays.

### Model tools and compatibility
- Convert multiple local weight files in one operation. In the desktop app, save all results or move converted PTH files into the model library.
- Migrated weight normalization in the RVC code while preserving existing checkpoint keys. The bundled Windows runtime also updates the Fairseq call used when loading HuBERT.

### Windows download

[Download Ilaria RVC 3.0.0 with the NVIDIA runtime](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) (5.14 GB).

Extract the ZIP to a new folder and run `Ilaria RVC.exe`. To use the classic Web UI, open `app/ILARIA_RVC.bat` or `app/ILARIA_RVC_LOGS.bat`. The package includes Python 3.10, PyTorch 2.10, CUDA 12.8, and the base training assets. To bring over your existing voices, copy their model folders from your previous installation into `models/`.

## 3.0.1

- Added microphone input selection and recording in Single and Batch Inference in the desktop app.
- Stopping a recording loads it into Single Inference or adds it to the Batch input list.
- Refresh the microphone list after devices change. The selected input is kept when still available.
- Enabled in-app updating for the NVIDIA desktop build through the 3.0.0.1 updater bridge.

## 3.0.2

- Moved embedder and pretrained downloads to Advanced Stuff > Training Downloads. Search the catalog and filter by sample rate.
- Redesigned desktop navigation with smoother scrolling, animated panels and a more responsive dashboard.
- Grouped the four training steps with separate logs and clearer progress, error and save states.
- Improved model drag and drop and the TTS layout on smaller screens.

Open System & Updates > Updates & App, click Check for Updates, then Download & Restart. From 3.0.1, install the small 3.0.1.1 updater first. Repeat after restart to install 3.0.2. The runtime and personal files stay in place.

## 3.1.0

- Select 22k under Training > Sample Rate to activate native Redpanda VC training at 22,000 Hz. Other sample rates keep their settings.
- Legacy Core 3 is selected by default with ContentVec. Choose From scratch to skip the pretrained download. Spin-v2 trains from scratch.
- Train in FP32 with RMVPE, multiple speakers, step checkpoints, Resume and automatic FAISS index creation. Start with batch size 1 on a 12 GB GPU.
- Load compatible Redpanda voices in Single and Batch Inference and export to ONNX. Tested on CPU and NVIDIA CUDA for RVC v2 HiFi-GAN NSF. ONNX tested on CPU only.
- Save epoch and step counts in new voice exports and retry uploads when Windows temporarily locks a file.

In System & Updates > Updates & App, choose Check for Updates, then Download & Restart. From 3.0.2, install 3.0.2.1 first and repeat after restart for 3.1.0. Earlier 3.0.x installations may need additional checks. This patch keeps your existing runtime. The first 22k run downloads missing weights and verifies them before use.
