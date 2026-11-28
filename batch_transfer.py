import os
import random
import shutil
import string
import subprocess
import sys
import urllib.parse
import uuid
import zipfile
from huggingface_hub import HfApi, upload_file


def generate_garbage_ext(length: int = 5) -> str:
    chars = string.ascii_lowercase + string.digits
    return "".join(random.choices(chars, k=length))


def extract_display_name(magnet_link: str) -> str:
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(magnet_link).query)
    return qs.get("dn", ["Unknown Torrent"])[0]


def load_links() -> list[str]:
    single_link = os.environ.get("MAGNET_LINK", "").strip()
    if single_link:
        return [single_link]

    if not os.path.exists("links.txt"):
        sys.exit("Error: No MAGNET_LINK input provided and links.txt was not found.")

    links = []
    with open("links.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                links.append(line)

    if not links:
        sys.exit("Error: links.txt has no active magnet links.")
    return links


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
    """
    Packs downloaded files into a ZIP_STORED archive and deletes each source
    file right after archiving to keep peak disk usage near 1x.
    """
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
    token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = os.environ.get("HF_REPO_ID", "").strip()
    repo_type = os.environ.get("HF_REPO_TYPE", "dataset").strip() or "dataset"
    private = os.environ.get("PRIVATE_REPO", "true").lower() == "true"
    custom_ext = os.environ.get("CUSTOM_EXT", "").strip()

    if not token or not repo_id:
        sys.exit("Error: HF_TOKEN secret and HF_REPO_ID input are required.")

    links = load_links()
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
            archive_path, size_gb = zip_and_reclaim(work_dir)
            shutil.rmtree(work_dir, ignore_errors=True)

            base_name = os.path.splitext(os.path.basename(archive_path))[0]
            ext = custom_ext.lstrip(".") if custom_ext else generate_garbage_ext()
            path_in_repo = f"{base_name}.{ext}"

            print(f"Uploading as '{path_in_repo}'...")
            file_url = upload_file(
                path_or_fileobj=archive_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                token=token,
                commit_message=f"Upload {path_in_repo}",
            )
            print(f"Done: {path_in_repo} -> {file_url}")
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
            # Always clear disk before starting the next link
            shutil.rmtree(work_dir, ignore_errors=True)
            if archive_path and os.path.exists(archive_path):
                os.remove(archive_path)

    write_summary(results)

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
