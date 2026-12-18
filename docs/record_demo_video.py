"""Enregistre automatiquement une vidéo de démonstration MP4 de l'application Streamlit.

Pré-requis :
    uv pip install playwright imageio-ffmpeg
    playwright install ffmpeg

Usage :
    python docs/record_demo_video.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUTPUT_MP4 = Path("docs/demo/smart_university_agents_demo.mp4")


def wait_for_streamlit_ready(url: str, timeout: float = 60.0) -> None:
    """Attend que le serveur Streamlit réponde sur `/_stcore/health`."""
    deadline = time.time() + timeout
    health_url = f"{url.rstrip('/')}/_stcore/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Streamlit non prêt après {timeout} s sur {url}")


def wait_for_llm_reply(
    page: Page,
    expected_routes: int,
    log_path: Path | None = None,
    timeout_s: float = 240.0,
) -> None:
    """Attend que le N-ième tour assistant complet (avec 'Chemin de routage') soit affiché."""
    start = time.time()
    last_log = 0.0
    state: dict[str, object] = {}
    while time.time() - start < timeout_s:
        state = page.evaluate(
            """() => {
                const text = document.body.innerText || "";
                const routes = (text.match(/Chemin de routage/g) || []).length;
                const spinners = document.querySelectorAll('[data-testid="stSpinner"]').length;
                const busy = text.includes("Traitement multi-agents en cours") || text.includes("Recherche documentaire ChromaDB en cours");
                return { routes, spinners, busy };
            }"""
        )
        if state["routes"] >= expected_routes and state["spinners"] == 0 and not state["busy"]:
            time.sleep(2.0)
            return
        elapsed = time.time() - start
        if elapsed - last_log >= 15.0:
            last_line = ""
            if log_path and log_path.exists():
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines:
                    last_line = lines[-1][:140]
            print(f"    ... attente ({elapsed:.0f}s) état={state} | log={last_line}", flush=True)
            last_log = elapsed
        time.sleep(1.5)
    raise TimeoutError(
        f"Délai dépassé ({timeout_s} s) en attendant {expected_routes} réponses (état={state})"
    )


def scroll_to_bottom(page: Page) -> None:
    """Fait défiler doucement la zone principale vers la dernière réponse."""
    page.evaluate(
        """() => {
            const main = document.querySelector('[data-testid="stMain"]') || document.documentElement;
            main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
        }"""
    )
    time.sleep(1.5)


def submit_question(
    page: Page,
    question: str,
    expected_routes: int,
    log_path: Path | None = None,
) -> None:
    """Saisit une question dans le champ de chat Streamlit et attend la réponse."""
    chat_box = page.get_by_placeholder("Posez votre question universitaire...")
    chat_box.click()
    chat_box.fill(question)
    time.sleep(0.6)
    chat_box.press("Enter")
    wait_for_llm_reply(page, expected_routes=expected_routes, log_path=log_path)
    scroll_to_bottom(page)


def run_demo_scenario(page: Page, url: str, log_path: Path | None = None) -> None:
    """Exécute le scénario de démonstration multi-agents dans le navigateur."""
    print("[1/5] Ouverture de l'interface Streamlit...", flush=True)
    page.goto(url, wait_until="networkidle")
    page.wait_for_selector("text=Assistant Universitaire Multi-Agents", timeout=30_000)
    page.wait_for_selector("text=80 chunks", timeout=30_000)
    time.sleep(2.5)

    print("[2/5] Consultation de l'onglet Architecture & Évaluation...", flush=True)
    page.get_by_role("tab", name="🏗️ Architecture & Évaluation").click()
    time.sleep(2.0)
    page.mouse.wheel(0, 420)
    time.sleep(2.0)
    page.get_by_role("tab", name="💬 Assistant Conversationnel").click()
    time.sleep(1.5)

    print("[3/5] Question ENSTAB Orientation (Départements, Filières, Clubs)...", flush=True)
    submit_question(
        page,
        "Quels sont les départements, les filières et les clubs étudiants de l'ENSTAB ?",
        expected_routes=1,
        log_path=log_path,
    )
    expanders = page.locator('[data-testid="stExpander"] summary')
    if expanders.count() > 0:
        expanders.last.scroll_into_view_if_needed()
        expanders.last.click()
        time.sleep(2.0)
        scroll_to_bottom(page)
    page.screenshot(path="docs/screenshots/04_enstab_streaming_ui.png", full_page=False)

    print("[4/5] Question Mixte (Orientation + Calendrier PFE/Examens)...", flush=True)
    submit_question(
        page,
        "Quels sont les débouchés de la filière TIISE et quand ont lieu les examens finaux du S2 ?",
        expected_routes=2,
        log_path=log_path,
    )
    expanders = page.locator('[data-testid="stExpander"] summary')
    if expanders.count() > 1:
        expanders.last.scroll_into_view_if_needed()
        expanders.last.click()
        time.sleep(2.0)
        scroll_to_bottom(page)

    print("[5/5] Questions Ambiguë et Hors périmètre...", flush=True)
    submit_question(
        page,
        "C'est quand la date limite exactement ?",
        expected_routes=3,
        log_path=log_path,
    )
    submit_question(
        page,
        "Quelle est la météo prévue demain ?",
        expected_routes=4,
        log_path=log_path,
    )
    time.sleep(2.5)


def convert_webm_to_mp4(webm_path: Path, mp4_path: Path) -> None:
    """Convertit la capture brute WebM en MP4 H.264 compatible tous lecteurs."""
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(webm_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def warm_up_backend() -> None:
    """Réveille Ollama avant le début de l'enregistrement."""
    print("[0/5] Préchauffage Ollama...", flush=True)
    from src.rag.llm import get_llm

    get_llm().invoke("Réponds simplement OK.")


def main() -> None:
    """Lance Streamlit, enregistre la démo complète et exporte le MP4."""
    warm_up_backend()
    port = 8503
    url = f"http://localhost:{port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="demo_video_"))
    log_path = tmp_dir / "streamlit.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            f"--server.port={port}",
            "--server.headless=true",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    try:
        wait_for_streamlit_ready(url, timeout=60.0)
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="msedge", headless=True)
            except Exception:
                browser = p.chromium.launch(headless=True)

            context = browser.new_context(
                viewport={"width": 1280, "height": 760},
                record_video_dir=str(tmp_dir),
                record_video_size={"width": 1280, "height": 760},
            )
            page = context.new_page()
            run_demo_scenario(page, url, log_path=log_path)
            video_path = Path(page.video.path())
            context.close()
            browser.close()

        print("Conversion WebM -> MP4...", flush=True)
        convert_webm_to_mp4(video_path, OUTPUT_MP4)
        size_mb = OUTPUT_MP4.stat().st_size / (1024 * 1024)
        print(f"Vidéo MP4 enregistrée : {OUTPUT_MP4} ({size_mb:.2f} Mo)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
