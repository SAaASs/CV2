import json
import os
import sys
from ultralytics import YOLOE

def parse_classes(prompt: str):
    parts = [p.strip() for p in prompt.split(",") if p.strip()]
    return parts if parts else [prompt.strip()]

def to_float_list(x):
    return [float(v) for v in x]

def main(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    source = cfg["source"]
    prompt = cfg["prompt"]
    weights = cfg["weights"]
    tracker = cfg["tracker"]
    conf = float(cfg["conf"])
    iou = float(cfg["iou"])
    imgsz = int(cfg["imgsz"])

    project = cfg["project"]
    name = cfg["name"]

    save_txt = bool(cfg.get("save_txt", False))
    export_jsonl = bool(cfg.get("export_jsonl", False))
    include_masks = bool(cfg.get("include_masks", False))

    print(f"[runner] source={source}")
    print(f"[runner] prompt={prompt}")
    print(f"[runner] weights={weights} tracker={tracker} conf={conf} iou={iou} imgsz={imgsz}")
    print(f"[runner] save_txt={save_txt} export_jsonl={export_jsonl} include_masks={include_masks}")

    model = YOLOE(weights)
    names = parse_classes(prompt)

    # text embeddings + set classes
    pe = model.get_text_pe(names)
    model.set_classes(names, pe)

    kwargs = dict(
        source=source,
        tracker=tracker,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        show=False,
        save=True,
        project=project,
        name=name,
        exist_ok=True,
    )

    if save_txt:
        kwargs["save_txt"] = True
        kwargs["save_conf"] = True

    # Если нужен экспорт — идём через stream=True, чтобы видеть results по кадрам
    if export_jsonl:
        out_dir = os.path.join(project, name)
        os.makedirs(out_dir, exist_ok=True)
        jsonl_path = os.path.join(out_dir, "tracks.jsonl")

        with open(jsonl_path, "w", encoding="utf-8") as jf:
            for frame_idx, r in enumerate(model.track(stream=True, **kwargs)):
                dets = []

                # boxes
                if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
                    boxes = r.boxes
                    xyxy = boxes.xyxy.cpu().tolist()
                    confs = boxes.conf.cpu().tolist()
                    clss = boxes.cls.cpu().tolist()

                    # track ids (может быть None, зависит от трекера/версии)
                    ids = None
                    try:
                        ids = boxes.id
                    except Exception:
                        ids = None
                    if ids is not None:
                        ids = ids.cpu().tolist()
                    else:
                        ids = [None] * len(xyxy)

                    # masks (очень тяжело по размеру, включай только если реально надо)
                    masks_polys = None
                    if include_masks and getattr(r, "masks", None) is not None and r.masks is not None:
                        try:
                            # r.masks.xy -> list[np.ndarray(N,2)] по экземплярам
                            masks_polys = []
                            for poly in r.masks.xy:
                                pts = poly.tolist()
                                masks_polys.append([[float(x), float(y)] for x, y in pts])
                        except Exception:
                            masks_polys = None

                    for i in range(len(xyxy)):
                        cls_id = int(clss[i])
                        name_str = None
                        try:
                            name_str = r.names.get(cls_id) if isinstance(r.names, dict) else None
                        except Exception:
                            name_str = None

                        det = {
                            "track_id": (int(ids[i]) if ids[i] is not None else None),
                            "cls": cls_id,
                            "name": name_str,
                            "conf": float(confs[i]),
                            "xyxy": to_float_list(xyxy[i]),
                        }
                        if masks_polys is not None and i < len(masks_polys):
                            det["mask"] = masks_polys[i]

                        dets.append(det)

                rec = {
                    "frame": frame_idx,
                    "detections": dets,
                }
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[runner] tracks.jsonl saved: {jsonl_path}")
    else:
        model.track(**kwargs)

    print("[runner] DONE")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python runner.py <config.json>")
        sys.exit(2)
    main(sys.argv[1])
