import gradio as gr
import pandas as pd
import tempfile
import os
import soundfile as sf
import sherpa_onnx
import time
import zipfile
from kokoro_onnx import Kokoro
from misaki import ja

# Load English Amy TTS model (adjust path if needed)
en_vits_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model="./models/vits-piper-en_US-amy-medium/en_US-amy-medium.onnx",
                lexicon="",
                data_dir="./models/vits-piper-en_US-amy-medium/espeak-ng-data",
                dict_dir="",
                tokens="./models/vits-piper-en_US-amy-medium/tokens.txt",
            ),
            provider="cpu",
            debug=False,
            num_threads=4,
        ),
        rule_fsts="",
        max_num_sentences=1,
    )

es_vits_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model="./models/vits-piper-es_MX-claude-high/es_MX-claude-high.onnx",
                lexicon="",
                data_dir="./models/vits-piper-es_MX-claude-high/espeak-ng-data",
                dict_dir="",
                tokens="./models/vits-piper-es_MX-claude-high/tokens.txt",
            ),
            provider="cpu",
            debug=False,
            num_threads=4,
        ),
        rule_fsts="",
        max_num_sentences=1,
    )

zh_cn_vits_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model="./models/vits-piper-zh_CN-huayan-medium/zh_CN-huayan-medium.onnx",
                lexicon="",
                data_dir="./models/vits-piper-zh_CN-huayan-medium/espeak-ng-data",
                dict_dir="",
                tokens="./models/vits-piper-zh_CN-huayan-medium/tokens.txt",
            ),
            provider="cpu",
            debug=False,
            num_threads=4,
        ),
        rule_fsts="",
        max_num_sentences=1,
    )

fr_vits_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model="./models/vits-piper-fr_FR-siwis-medium/fr_FR-siwis-medium.onnx",
                lexicon="",
                data_dir="./models/vits-piper-fr_FR-siwis-medium/espeak-ng-data",
                dict_dir="",
                tokens="./models/vits-piper-fr_FR-siwis-medium/tokens.txt",
            ),
            provider="cpu",
            debug=False,
            num_threads=4,
        ),
        rule_fsts="",
        max_num_sentences=1,
    )

ko_tts = Kokoro("./models/kokoro-v1.0.onnx", "./models/voices-v1.0.bin")
ja_tts = Kokoro("./models/kokoro-v1.0.onnx", "./models/voices-v1.0.bin", vocab_config="./models/config.json")
en_tts = sherpa_onnx.OfflineTts(en_vits_config)
es_tts = sherpa_onnx.OfflineTts(es_vits_config)
fr_tts = sherpa_onnx.OfflineTts(fr_vits_config)
zh_cn_tts = sherpa_onnx.OfflineTts(zh_cn_vits_config)

def text_to_speech(text_input, csv_file, language):
    """
    - If CSV is uploaded → each row decides language from 'language' column
    - If Textbox is used → fallback to dropdown 'language'
    """

    audio_outputs = [None] * 10
    results_text = ""
    all_audio_files = []

    if csv_file is not None:
        try:
            df = pd.read_csv(csv_file.name)
            results_text = f"Processed CSV with {len(df)} rows:\n\n"

            for i, row in df.iterrows():
                text = str(row.get("text", "")).strip()
                lang = str(row.get("language", "")).strip()
                file_id = str(row.get("id", f"row_{i+1}")).strip()

                if not text or not lang:
                    continue

                # pick correct TTS per row
                if lang == "en":
                    tts = en_tts
                elif lang == "es":
                    tts = es_tts
                elif lang == "fr":
                    tts = fr_tts
                elif lang.startswith("zh"):
                    tts = zh_cn_tts
                elif lang == "ko":
                    print(f"Audio Generation Started for {text}!!!")
                    start_time = time.time()
                    samples, sample_rate = ko_tts.create(text, voice="jf_alpha", speed=1.0, lang="ko")
                    end_time = time.time()
                    print(f"Audio for {text} is generated in {end_time-start_time}")
                    out_wav = tempfile.mktemp(suffix=f"_{file_id}.wav")
                    sf.write(out_wav, samples, sample_rate)
                    all_audio_files.append((file_id, out_wav))
                    
                    if i < 10:  # preview only first 10
                        audio_outputs[i] = out_wav
                    continue
                elif lang == "ja":
                    g2p = ja.JAG2P()
                    phonemes = g2p(text)
                    print(f"Audio Generation Started for {text}!!!")
                    start_time = time.time()
                    samples, sample_rate = ja_tts.create(phonemes, voice="jf_alpha", speed=1.0, is_phonemes=True)
                    end_time = time.time()
                    print(f"Audio for {text} is generated in {end_time-start_time}")
                    out_wav = tempfile.mktemp(suffix=f"_{file_id}.wav")
                    sf.write(out_wav, samples, sample_rate)
                    all_audio_files.append((file_id, out_wav))
                    
                    if i < 10:  # preview only first 10
                        audio_outputs[i] = out_wav
                    continue
                else:
                    results_text += f"{i+1}. Skipped \"{text}\" (unsupported language: {lang})\n"
                    continue

                # generate speech
                start_time = time.time()
                audio = tts.generate(text, speed=0.8)
                end_time = time.time()

                print(f"Audio for {text} is generated in {end_time-start_time}")
                
                # save with id-based name
                out_wav = tempfile.mktemp(suffix=f"_{file_id}.wav")
                sf.write(out_wav, audio.samples, audio.sample_rate)
                all_audio_files.append((file_id, out_wav))

                if i < 10:  # preview only first 10
                    audio_outputs[i] = out_wav

                results_text += f"{i+1}. \"{text}\" [{lang}] → {file_id}.wav ({end_time-start_time:.2f}s)\n"
                
            # create zip of all
            zip_path = None
            if all_audio_files:
                zip_path = tempfile.mktemp(prefix="tts_outputs_", suffix=".zip")
                with zipfile.ZipFile(zip_path, "w") as zipf:
                    for file_id, file_path in all_audio_files:
                        zipf.write(file_path, f"{file_id}.wav")

        except Exception as e:
            return f"Error processing CSV: {e}", *([None]*10), None

    # --- SINGLE TEXT CASE ---
    elif text_input and text_input.strip():
        text = text_input.strip()

        # use dropdown language
        if language == "English":
            tts = en_tts
        elif language == "Spanish":
            tts = es_tts
        elif language == "French":
            tts = fr_tts
        elif language == "Chinese":
            tts = zh_cn_tts
        elif language == "Korean":
            print(f"Audio Generation Started for {text}!!!")
            start_time = time.time()
            samples, sample_rate = ko_tts.create(text, voice="jf_alpha", speed=1.0, lang="ko")
            end_time = time.time()
            print(f"Audio for {text} is generated in {end_time-start_time}")
            out_wav = tempfile.mktemp(suffix=f"_{language}_1.wav")
            sf.write(out_wav, samples, sample_rate)
            all_audio_files.append((language, out_wav))
            audio_outputs[0] = out_wav
            results_text =  f"Generated audio for: \"{text}\" [{language}] in {end_time-start_time:.2f}s"
        elif language == "Japanese":
            g2p = ja.JAG2P()
            phonemes = g2p(text)
            print(f"Audio Generation Started for {text}!!!")
            start_time = time.time()
            samples, sample_rate = ja_tts.create(phonemes, voice="jf_alpha", speed=1.0, is_phonemes=True)
            end_time = time.time()
            print(f"Audio for {text} is generated in {end_time-start_time}")
            out_wav = tempfile.mktemp(suffix=f"_{language}_1.wav")
            sf.write(out_wav, samples, sample_rate)
            all_audio_files.append((language, out_wav))
            audio_outputs[0] = out_wav
            results_text =  f"Generated audio for: \"{text}\" [{language}] in {end_time-start_time:.2f}s"
        else:
            return f"Language not supported: {language}", *([None]*10), None

        if language in ["English", "French", "Spanish", "Chinese"]:
            start_time = time.time()
            audio = tts.generate(text, speed=0.8)
            end_time = time.time()

            print(f"Audio for {text} is generated in {end_time-start_time}")
            
            out_wav = tempfile.mktemp(suffix=".wav")
            sf.write(out_wav, audio.samples, audio.sample_rate)

            audio_outputs[0] = out_wav
            all_audio_files.append(out_wav)

            results_text = f"Generated audio for: \"{text}\" [{language}] in {end_time-start_time:.2f}s"

        # zip single file
        zip_path = tempfile.mktemp(prefix="tts_output_", suffix=".zip")
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.write(out_wav, "audio_1.wav")

    else:
        return "Please enter text or upload a CSV file", *([None]*10), None

    return results_text, *audio_outputs, zip_path

def main():
    custom_css = """
    body {
        background-color: #1a1a1a;
        color: #e0e0e0;
    }
    .container {
        max-width: 900px;
        margin: 20px auto;
        padding: 20px;
        background: #2a2a2a;
        border-radius: 10px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.5);
    }
    .input-section, .output-section {
        margin: 10px 0;
        padding: 15px;
        background: #333;
        border-radius: 5px;
    }
    .gr-button {
        background: #ff4444;
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
        font-size: 16px;
        cursor: pointer;
    }
    .gr-button:hover {
        background: #cc0000;
    }
    """

    with gr.Blocks(css=custom_css, title="TTS Demo") as demo:
        gr.Markdown("# 🗣️ Text to Speech")
        gr.Markdown("Enter text or upload a CSV file to generate English speech. Up to 10 audio files will be displayed.")
        
        with gr.Accordion("Instructions", open=False):
            gr.Markdown("""
            **How to use:**
            1. Select the output language.
            2. Enter text in the textbox OR upload a CSV file.
            3. Click 'Convert to Speech' to generate audio.
            
            **CSV format:** Must have a column named **language** and **text**  
            Other columns (id, scenario, language) are optional.
            
            **Note:** Maximum 10 audio files will be displayed from CSV processing. For all files you can have zip folder from the UI.
            """)

        with gr.Column(elem_classes="container"):
            language = gr.Dropdown(
                choices=["English", "Spanish", "French", "Japanese", "Korean", "Chinese"],
                value="English",
                label="Output Language"
            )
            with gr.Row():
                text_input = gr.Textbox(
                    label="Enter Text",
                    placeholder="Type your text here...",
                    lines=3,
                    elem_classes="input-section"
                )
                csv_file = gr.File(
                    label="Upload CSV",
                    file_types=[".csv"],
                    elem_classes="input-section"
                )
            convert_btn = gr.Button("Convert to Speech", elem_classes="gr-button")
            
            # Output components
            results_output = gr.Textbox(
                label="Processing Results",
                interactive=False,
                lines=6
            )
            
            zip_file = gr.File(label="Download All Audio (ZIP)", type="filepath")
            
            # Multiple audio outputs
            audio1 = gr.Audio(label="Audio 1", type="filepath")
            audio2 = gr.Audio(label="Audio 2", type="filepath")
            audio3 = gr.Audio(label="Audio 3", type="filepath")
            audio4 = gr.Audio(label="Audio 4", type="filepath")
            audio5 = gr.Audio(label="Audio 5", type="filepath")
            audio6 = gr.Audio(label="Audio 6", type="filepath")
            audio7 = gr.Audio(label="Audio 7", type="filepath")
            audio8 = gr.Audio(label="Audio 8", type="filepath")
            audio9 = gr.Audio(label="Audio 9", type="filepath")
            audi010 = gr.Audio(label="Audio 10", type="filepath")

            convert_btn.click(
                fn=text_to_speech,
                inputs=[text_input, csv_file, language],
                outputs=[results_output, audio1, audio2, audio3, audio4, audio5, audio6, audio7, audio8, audio9, audi010, zip_file]
            )

    demo.launch(share=True)

if __name__ == "__main__":
    main()