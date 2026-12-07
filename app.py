"""Gradio web app.
    python app.py              -> Bangla interface (default) at http://127.0.0.1:7860
    python app.py --lang en    -> English interface
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from src.i18n import t  # noqa: E402
from src.predict import Predictor  # noqa: E402

CSS = """
.gradio-container {max-width: 1200px !important; margin: auto;}
.gradio-container, .gradio-container * {font-family: 'Hind Siliguri', 'Noto Sans Bengali', 'Inter', sans-serif;}
#hero {background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 55%, #40916c 100%);
       border-radius: 16px; padding: 26px 30px; color: #fff;}
#hero h1 {color: #fff; margin: 0 0 6px 0; font-size: 1.9rem; line-height: 1.4;}
#hero p {color: #d8f3dc; margin: 0; font-size: 1.05rem; line-height: 1.6;}
.status {border-radius: 12px; padding: 14px 18px; font-weight: 600; font-size: 1.05rem; line-height: 1.6;}
.status-ok {background: #d8f3dc; color: #1b4332; border: 1px solid #95d5b2;}
.status-sick {background: #fff3cd; color: #7a4b00; border: 1px solid #ffda6a;}
.status-warn {background: #fde2e1; color: #8a1c1c; border: 1px solid #f5a3a0;}
.status-idle {background: #f1f5f2; color: #52665a; border: 1px dashed #b7c9bd;}
#disclaimer {font-size: 0.92rem; color: #52665a; border-top: 1px solid #e3ebe5; padding-top: 10px; line-height: 1.6;}
"""

THEME = gr.themes.Soft(primary_hue="green", secondary_hue="emerald", neutral_hue="stone",
                       font=[gr.themes.GoogleFont("Hind Siliguri"), gr.themes.GoogleFont("Inter"), "sans-serif"])

LANG = config.LANGUAGE
predictor: Predictor | None = None
load_error: str | None = None


def status_html(kind: str, text: str) -> str:
    return f'<div class="status status-{kind}">{text}</div>'


def idle() -> str:
    return status_html("idle", t("idle", LANG))


def empty_outputs(status: str):
    return (status, "", "", "", "", None, "", "", "", "", None, None, None)


def detect(upload_img, camera_img):
    image = upload_img if upload_img is not None else camera_img
    if image is None:
        return empty_outputs(status_html("warn", t("no_image", LANG)))
    if predictor is None:
        return empty_outputs(status_html("warn", f"{t('model_missing', LANG)} {load_error}"))

    r = predictor.predict(image, with_cam=True)
    top = {f"{x['plant']}: {x['condition']}": x["confidence"] for x in r.get("top_k", [])} or None

    if r["status"] in ("bad_quality", "unknown"):
        na = t("not_identified", LANG)
        return (status_html("warn", r["message"]), na, na, "", "", top, "", "", "", "", None, None, None)

    conf = r["confidence_text"]
    if r["status"] == "uncertain":
        status = status_html("warn", f"{r['message']}<br><small>{t('low_conf_note', LANG, conf=conf)}</small>")
        info = [t("info_hidden", LANG)] * 4
    else:
        kind = "ok" if r["is_healthy"] else "sick"
        status = status_html(kind, t("result_line", LANG, plant=r["plant"], condition=r["condition"], conf=conf))
        info = [r["info"][k] for k in ("symptoms", "causes", "treatment", "prevention")]

    original, heat, overlay = r["gradcam"]
    return (status, r["plant"], r["condition"], conf, r["health"], top, *info, original, heat, overlay)


def build_ui() -> gr.Blocks:
    major = int(gr.__version__.split(".")[0])
    blocks_kw = {} if major >= 6 else {"theme": THEME, "css": CSS}
    with gr.Blocks(title=t("title", LANG).replace("🌱 ", ""), **blocks_kw) as demo:
        gr.HTML(f'<div id="hero"><h1>{t("title", LANG)}</h1><p>{t("description", LANG)}</p></div>')

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab(t("tab_upload", LANG)):
                        upload = gr.Image(type="pil", sources=["upload", "clipboard"], label=t("img_upload", LANG), height=330)
                    with gr.Tab(t("tab_camera", LANG)):
                        camera = gr.Image(type="pil", sources=["webcam"], label=t("img_camera", LANG), height=330)
                with gr.Row():
                    detect_btn = gr.Button(t("btn_detect", LANG), variant="primary", size="lg")
                    clear_btn = gr.Button(t("btn_clear", LANG), variant="secondary", size="lg")
                gr.Markdown(t("tips", LANG))

            with gr.Column(scale=6):
                status = gr.HTML(idle())
                with gr.Row():
                    plant = gr.Textbox(label=t("lbl_plant", LANG), interactive=False)
                    condition = gr.Textbox(label=t("lbl_condition", LANG), interactive=False)
                with gr.Row():
                    confidence = gr.Textbox(label=t("lbl_confidence", LANG), interactive=False)
                    health = gr.Textbox(label=t("lbl_health", LANG), interactive=False)
                top_k = gr.Label(label=t("lbl_topk", LANG), num_top_classes=config.TOP_K)

        with gr.Tabs():
            with gr.Tab(t("tab_symptoms", LANG)):
                symptoms = gr.Markdown()
            with gr.Tab(t("tab_causes", LANG)):
                causes = gr.Markdown()
            with gr.Tab(t("tab_treatment", LANG)):
                treatment = gr.Markdown()
            with gr.Tab(t("tab_prevention", LANG)):
                prevention = gr.Markdown()

        gr.Markdown(t("gradcam_title", LANG))
        with gr.Row():
            cam_orig = gr.Image(label=t("cam_original", LANG), interactive=False, height=260)
            cam_heat = gr.Image(label=t("cam_heatmap", LANG), interactive=False, height=260)
            cam_overlay = gr.Image(label=t("cam_overlay", LANG), interactive=False, height=260)

        plants = ", ".join(predictor.plants) if predictor else "-"
        gr.Markdown(f"{t('supported', LANG)} {plants}")
        gr.Markdown(f"⚠️ {t('disclaimer', LANG)}", elem_id="disclaimer")

        outputs = [status, plant, condition, confidence, health, top_k,
                   symptoms, causes, treatment, prevention, cam_orig, cam_heat, cam_overlay]
        detect_btn.click(detect, inputs=[upload, camera], outputs=outputs)
        clear_btn.click(lambda: (None, None, *empty_outputs(idle())), outputs=[upload, camera, *outputs])
    return demo


def main():
    global predictor, load_error, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_PATH)
    ap.add_argument("--lang", choices=["bn", "en"], default=config.LANGUAGE, help="bn = Bangla, en = English")
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860))))
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    args = ap.parse_args()
    LANG = args.lang
    try:
        predictor = Predictor(args.checkpoint, lang=LANG)
    except Exception as e:  # app still opens and explains the problem
        load_error = str(e)
        print(f"WARNING: {e}")

    demo = build_ui()
    launch_kw = {"theme": THEME, "css": CSS} if int(gr.__version__.split(".")[0]) >= 6 else {}
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, **launch_kw)


if __name__ == "__main__":
    main()
