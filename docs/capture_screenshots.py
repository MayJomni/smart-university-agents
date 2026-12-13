"""Script utilitaire pour générer automatiquement les captures d'écran de l'application Streamlit.

Pré-requis optionnel :
    uv pip install playwright
    playwright install chromium

Usage :
    python docs/capture_screenshots.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SCREENSHOTS_DIR = Path("docs/screenshots")


def main() -> None:
    """Lance Streamlit en arrière-plan et capture les écrans clés avec Playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "Playwright n'est pas installé. Exécutez : uv pip install playwright && playwright install chromium"
        ) from exc

    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/streamlit_app.py",
            "--server.port=8502",
            "--server.headless=true",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        time.sleep(5)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.goto("http://localhost:8502", wait_until="networkidle")
            time.sleep(2)
            page.screenshot(path=str(SCREENSHOTS_DIR / "01_interface_accueil.png"), full_page=True)

            # Exemple de question pédagogique (nécessite un LLM configuré dans .env)
            chat_input = page.get_by_placeholder("Posez votre question universitaire...")
            chat_input.fill("Quelle est la différence entre la régularisation L1 et L2 ?")
            chat_input.press("Enter")
            time.sleep(10)
            page.screenshot(
                path=str(SCREENSHOTS_DIR / "02_reponse_pedagogique.png"), full_page=True
            )

            browser.close()
            print(f"Captures enregistrées dans {SCREENSHOTS_DIR}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
