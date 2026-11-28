from datetime import datetime, timezone
import os
import random
import shutil
import string
import subprocess
import sys
import urllib.parse
import uuid
import zipfile
from huggingface_hub import HfApi, hf_hub_url, upload_file

COMPLETED_LINKS_FILE = ".run_completed_links.tmp"
HISTORY_ROWS_FILE = ".run_history_rows.tmp"


def generate_garbage_ext(length: int = 5) -> str:
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choices(chars, k=length))


def extract_display_name(magnet_link: str) -> str:
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(magnet_link).query)
    return qs.get("dn", ["Unknown Torrent"])[0].replace("|", "-")


def detect_downloaded_name(work_dir: str, fallback: str) -> str:
    entries = [e for e in os.listdir(work_dir) if not e.endswith(".aria2")]
    if len(entries) == 1:
        return entries[0].replace("|", "-")
    return fallback


def load_links() -> tuple[list[str], bool]:
    single_link = os.environ.get("MAGNET_LINK", "").strip()
    if single_link:
        return [single_link], False

    if not os.path.exists("links.txt"):
        return [], True

    links = []
    with open("links.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                links.append(line)

    return links, True


def download_magnet(magnet_link: str, work_dir: str) -> None:
    os.makedirs(work_dir, exist_ok=True)
    cmd = [
        "aria2c",
        f"--dir={work_dir}",
        "--seed-time=0",
        "--follow-torrent=mem",
        "--enable-dht=true",
        "--enable-peer-exchange=true",
        "--bt-enable-lpd=true",
        "--bt-max-peers=200",
        "--bt-stop-timeout=300",
        "--summary-interval=20",
        "--console-log-level=notice",
        magnet_link,
    ]
    subprocess.run(cmd, check=True)


def zip_and_reclaim(source_dir: str) -> tuple[str, float]:
    """Packs files with ZIP_STORED and deletes each source file right after archiving."""
    archive_path = f"{uuid.uuid4().hex}.zip"
    file_count = 0

    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as zf:
        for root, _, files in os.walk(source_dir):
            for name in sorted(files):
                if name.endswith(".aria2"):
                    continue
                full_path = os.path.join(root, name)
                rel_path = os.path.relpath(full_path, start=source_dir)
                zf.write(full_path, arcname=rel_path)
                os.remove(full_path)
                file_count += 1

    if file_count == 0:
        if os.path.exists(archive_path):
            os.remove(archive_path)
        raise RuntimeError("No downloaded files found to archive.")

    size_gb = os.path.getsize(archive_path) / (1024 ** 3)
    print(f"Archived {file_count} file(s) -> {archive_path} ({size_gb:.2f} GB)")
    return archive_path, size_gb


def apply_state() -> None:
    """Removes succeeded links from links.txt and appends upload logs to history.md."""
    if os.path.exists(COMPLETED_LINKS_FILE):
        with open(COMPLETED_LINKS_FILE, "r", encoding="utf-8") as f:
            completed = {line.strip() for line in f if line.strip()}
        os.remove(COMPLETED_LINKS_FILE)

        if completed and os.path.exists("links.txt"):
            with open("links.txt", "r", encoding="utf-8") as f:
                original_lines = f.readlines()

            remaining = [
                line for line in original_lines if line.strip() not in completed
            ]
            if not any(line.strip() for line in remaining):
                remaining = ["# Paste one magnet link per line\n"]

            with open("links.txt", "w", encoding="utf-8") as f:
                f.writelines(remaining)

    if os.path.exists(HISTORY_ROWS_FILE):
        with open(HISTORY_ROWS_FILE, "r", encoding="utf-8") as f:
            new_rows = [line for line in f if line.strip()]
        os.remove(HISTORY_ROWS_FILE)

        if new_rows:
            needs_header = (
                not os.path.exists("history.md")
                or os.path.getsize("history.md") == 0
            )
            with open("history.md", "a", encoding="utf-8") as f:
                if needs_header:
                    f.write("# Transfer History\n\n")
                    f.write(
                        "> Rename any downloaded file's extension back to `.zip` to extract.\n\n"
                    )
                    f.write("| Date (UTC) | Torrent | Uploaded As | Size | Link |\n")
                    f.write("|---|---|---|---|---|\n")
                f.writelines(new_rows)


def write_summary(results: list[dict]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return

    lines = [
        "### Batch Transfer Summary",
        "",
        "| # | Torrent | Uploaded As | Size | Status | Link |",
        "|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(results, start=1):
        link_md = f"[Download]({r['url']})" if r["url"] else "-"
        uploaded = f"`{r['remote_name']}`" if r["remote_name"] else "-"
        size = f"{r['size_gb']:.2f} GB" if r["size_gb"] is not None else "-"
        lines.append(
            f"| {idx} | {r['name']} | {uploaded} | {size} | {r['status']} | {link_md} |"
        )
    lines.append("")
    lines.append("> Rename any downloaded file's extension back to `.zip` to extract.")

    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    if "--apply-state" in sys.argv:
        apply_state()
        return

    token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = os.environ.get("HF_REPO_ID", "").strip()
    repo_type = os.environ.get("HF_REPO_TYPE", "dataset").strip() or "dataset"
    # Empty PRIVATE_REPO (on push events) defaults to True
    private = os.environ.get("PRIVATE_REPO", "").strip().lower() != "false"
    custom_ext = os.environ.get("CUSTOM_EXT", "").strip()

    if not token or not repo_id:
        sys.exit("Error: HF_TOKEN secret and HF_REPO_ID are required.")

    links, from_file = load_links()
    if not links:
        print("No active magnet links in links.txt — nothing to do.")
        return

    print(f"Queued {len(links)} magnet link(s) -> {repo_id}")

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type=repo_type,
        private=private,
        exist_ok=True,
    )

    results = []
    any_failed = False

    for idx, link in enumerate(links, start=1):
        name = extract_display_name(link)
        work_dir = os.path.join("downloads", f"job_{idx}")
        archive_path = None
        print(f"\n[{idx}/{len(links)}] Processing: {name}")

        try:
            download_magnet(link, work_dir)
            name = detect_downloaded_name(work_dir, fallback=name)
            archive_path, size_gb = zip_and_reclaim(work_dir)
            shutil.rmtree(work_dir, ignore_errors=True)

            base_name = os.path.splitext(os.path.basename(archive_path))[0]
            ext = custom_ext.lstrip(".") if custom_ext else generate_garbage_ext()
            path_in_repo = f"{base_name}.{ext}"

            print(f"Uploading as '{path_in_repo}'...")
            upload_file(
                path_or_fileobj=archive_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
                commit_message=f"Upload {path_in_repo}",
            )
            file_url = (
                hf_hub_url(
                    repo_id=repo_id,
                    filename=path_in_repo,
                    repo_type=repo_type,
                )
                + "?download=true"
            )
            print(f"Done: {path_in_repo} -> {file_url}")

            if from_file:
                with open(COMPLETED_LINKS_FILE, "a", encoding="utf-8") as f:
                    f.write(f"{link}\n")

            timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            with open(HISTORY_ROWS_FILE, "a", encoding="utf-8") as f:
                f.write(
                    f"| {timestamp} | {name} | `{path_in_repo}` | {size_gb:.2f} GB | [Download]({file_url}) |\n"
                )

            results.append(
                {
                    "name": name,
                    "remote_name": path_in_repo,
                    "size_gb": size_gb,
                    "status": "OK",
                    "url": file_url,
                }
            )
        except Exception as exc:
            any_failed = True
            print(f"Failed [{name}]: {exc}")
            results.append(
                {
                    "name": name,
                    "remote_name": "",
                    "size_gb": None,
                    "status": f"Failed: {type(exc).__name__}",
                    "url": "",
                }
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            if archive_path and os.path.exists(archive_path):
                os.remove(archive_path)

    write_summary(results)

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
