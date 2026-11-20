# RECOVERY AND RESUMABILITY PROTOCOL
## Interruption-Safe Execution Management
**Date:** 2026-11-20

---

## 1. PURPOSE

This protocol guarantees that training, feature extraction, and evaluation can survive unexpected shutdowns, laptop restarts, or environment terminations without corrupting stored state or requiring full restarts.

---

## 2. ATOMIC CHECKPOINTING ARCHITECTURE

All long-running persistence operations follow the **Write-Temp-Then-Replace** pattern:

```python
# Atomic save pattern
temp_path = destination_path.with_suffix(".tmp.pth")
torch.save(checkpoint_dict, temp_path)
os.replace(temp_path, destination_path)
```

**Benefits:**
- Eliminates partially-written or truncated checkpoint files caused by power loss or disconnection.
- File replacements on POSIX and NTFS filesystems are atomic operations.

---

## 3. CHECKPOINT PAYLOAD SCHEMA

Every model checkpoint saved to `checkpoints/` stores:

```python
{
    "epoch": current_epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    "best_val_macro_f1": best_metric,
    "random_states": {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state()
    },
    "config": experiment_config
}
```

---

## 4. RECOVERY PROCEDURE

On pipeline restart:
1. The trainer scans `checkpoints/` for `<model_name>_latest.pth`.
2. If found, it validates checkpoint dictionary keys and verifies that the manifest hash and class count match.
3. It restores epoch, model weights, optimizer momentum, and RNG states.
4. Training resumes seamlessly from `epoch + 1`.

---
*Maintained under Antigravity MLOps Policy*
