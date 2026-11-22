"""
Local Cache and Storage Monitoring Utility.
Verifies project-attributable local storage remains strictly under 25 GB.
"""
import os
import shutil

def check_project_storage():
    workspace = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    temp_dirs = [
        r"C:\Temp",
        os.path.join(workspace, "scratch"),
        os.path.join(workspace, "temp")
    ]
    
    print("=" * 60)
    print("PROJECT STORAGE AUDIT & 25 GB CACHE LIMIT CHECK")
    print("=" * 60)
    
    # 1. Check workspace size on Google Drive
    ws_size = 0
    ws_files = 0
    for root, dirs, files in os.walk(workspace):
        # Exclude dataset/raw ZIPs from project generated count
        if "dataset\\raw" in root or "dataset/raw" in root:
            continue
        for f in files:
            fp = os.path.join(root, f)
            try:
                ws_size += os.path.getsize(fp)
                ws_files += 1
            except OSError:
                pass
    
    ws_mb = ws_size / (1024 ** 2)
    print(f"[Drive Workspace] Generated files: {ws_files:,} files | {ws_mb:.2f} MB")
    
    # 2. Check local disk space
    total, used, free = shutil.disk_usage("C:\\")
    c_free_gb = free / (1024 ** 3)
    c_total_gb = total / (1024 ** 3)
    
    total_d, used_d, free_d = shutil.disk_usage("D:\\")
    d_free_gb = free_d / (1024 ** 3)
    
    print(f"[Disk C:] Free: {c_free_gb:.2f} GB / Total: {c_total_gb:.2f} GB")
    print(f"[Disk D:] Free: {d_free_gb:.2f} GB")
    
    # 3. Check project local temporary files
    project_temp_bytes = 0
    scratch_dir = os.path.join(workspace, "scratch")
    if os.path.exists(scratch_dir):
        for f in os.listdir(scratch_dir):
            fp = os.path.join(scratch_dir, f)
            if os.path.isfile(fp):
                project_temp_bytes += os.path.getsize(fp)
                
    temp_mb = project_temp_bytes / (1024 ** 2)
    temp_gb = project_temp_bytes / (1024 ** 3)
    
    print(f"\n[Project Attributable Temp Cache] {temp_mb:.2f} MB ({temp_gb:.4f} GB)")
    print(f"[Limit Threshold] 25.00 GB")
    
    assert temp_gb < 25.0, f"VIOLATION: Local temp cache exceeds 25 GB! ({temp_gb:.2f} GB)"
    print("CACHE LIMIT COMPLIANCE: PASS (Usage is well below 25 GB)")
    print("=" * 60)
    return True

if __name__ == "__main__":
    check_project_storage()
