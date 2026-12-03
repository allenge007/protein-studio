import { useEffect, useRef, useState } from "react";
import { Expand, ExternalLink, RotateCcw, Settings2 } from "lucide-react";
import { Empty, IconButton, Segments } from "./ui";
import { assetUrl } from "./api";

declare global {
  interface Window {
    molstar: any;
  }
}

let molstarPromise: Promise<any> | undefined;

function loadMolstar(): Promise<any> {
  if (typeof window === "undefined") return Promise.reject(new Error("No window"));
  if (window.molstar) return Promise.resolve(window.molstar);
  return (molstarPromise ??= new Promise((resolve, reject) => {
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = "/vendor/molstar.css";
    document.head.append(css);
    const script = document.createElement("script");
    script.src = "/vendor/molstar.js";
    script.onload = () => resolve(window.molstar);
    script.onerror = () => {
      molstarPromise = undefined;
      reject(Error("Mol* 资源暂不可读"));
    };
    document.head.append(script);
  }));
}

export function MolstarViewer({
  cifRelpath,
  label,
  tierLabel = "ESMFold2 fp32",
  dark,
}: {
  cifRelpath?: string | null;
  label: string;
  tierLabel?: string;
  dark: boolean;
}) {
  const mount = useRef<HTMLDivElement>(null);
  const viewer = useRef<any>(null);
  const ready = useRef<Promise<any> | null>(null);
  const serial = useRef<Promise<unknown>>(Promise.resolve());
  const [mode, setMode] = useState("surface");
  const [state, setState] = useState<"empty" | "loading" | "ready" | "error">(cifRelpath ? "loading" : "empty");
  const [loadedKey, setLoadedKey] = useState("");
  const [large, setLarge] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const key = `${label}:${cifRelpath || ""}:${mode}`;

  useEffect(() => {
    let disposed = false;
    ready.current = loadMolstar()
      .then((lib) => {
        if (disposed || !mount.current) return null;
        return lib.Viewer.create(mount.current, {
          layoutIsExpanded: false,
          layoutShowControls: false,
          layoutShowSequence: false,
          layoutShowLog: false,
          layoutShowLeftPanel: false,
          viewportShowExpand: false,
          viewportShowSelectionMode: false,
          viewportShowAnimation: false,
        });
      })
      .then((v) => {
        if (disposed) {
          v?.dispose();
          return null;
        }
        viewer.current = v;
        return v;
      })
      .catch(() => {
        if (!disposed) setState("error");
        return null;
      });
    return () => {
      disposed = true;
      viewer.current?.dispose();
      viewer.current = null;
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;
    setState(cifRelpath ? "loading" : "empty");
    setLoadedKey("");
    serial.current = serial.current
      .catch(() => {})
      .then(async () => {
        try {
          const own = await ready.current;
          if (!own || cancelled) return;
          const p = own.plugin;
          await p.clear();
          if (!cifRelpath || cancelled) return;
          const res = await fetch(assetUrl(cifRelpath), { signal: controller.signal });
          if (!res.ok) throw Error("结构文件暂不可读");
          const raw = await res.text();
          if (cancelled) return;
          const node = await p.builders.data.rawData({ data: raw, label });
          const trajectory = await p.builders.structure.parseTrajectory(
            node,
            cifRelpath.toLowerCase().endsWith(".pdb") ? "pdb" : "mmcif",
          );
          if (cancelled) return;
          const model = await p.builders.structure.createModel(trajectory);
          const struct = await p.builders.structure.createStructure(model);
          const polymer = await p.builders.structure.tryCreateComponentStatic(struct, "polymer");
          if (polymer) {
            await p.builders.structure.representation.addRepresentation(polymer, {
              type: "cartoon",
              color: mode === "plddt" ? "plddt-confidence" : "chain-id",
            });
            if (mode === "surface") {
              await p.builders.structure.representation.addRepresentation(polymer, {
                type: "gaussian-surface",
                color: "chain-id",
                typeParams: { alpha: 0.18, smoothness: 1.2 },
              });
            }
          }
          for (const kind of ["branched", "ligand"]) {
            const part = await p.builders.structure.tryCreateComponentStatic(struct, kind);
            if (part) {
              await p.builders.structure.representation.addRepresentation(part, {
                type: "ball-and-stick",
                color: "element-symbol",
              });
            }
          }
          if (cancelled) return;
          p.canvas3d?.setProps({ renderer: { backgroundColor: dark ? 0x151e2b : 0xf4f7fb } });
          p.canvas3d?.requestCameraReset();
          setLoadedKey(key);
          setState("ready");
        } catch {
          if (!cancelled && !controller.signal.aborted) setState("error");
        }
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [cifRelpath, label, mode]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLarge(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    viewer.current?.plugin?.canvas3d?.setProps({
      renderer: { backgroundColor: dark ? 0x151e2b : 0xf4f7fb },
    });
  }, [dark]);

  useEffect(() => {
    viewer.current?.plugin?.layout?.setProps({ showControls: advanced });
  }, [advanced, state]);

  return (
    <div className={"structure-block " + (large ? "viewer-expanded" : "")}>
      <div className="structure-toolbar">
        <Segments
          value={mode}
          onChange={setMode}
          ariaLabel="3D 显示模式"
          items={[
            ["surface", "表面与折叠"],
            ["chain", "链着色"],
            ["plddt", "pLDDT"],
          ]}
        />
        <div className="actions">
          <IconButton
            label="重置结构视角"
            onClick={() => viewer.current?.plugin?.canvas3d?.requestCameraReset()}
          >
            <RotateCcw size={16} />
          </IconButton>
          <IconButton label="Mol* 高级工具" onClick={() => setAdvanced((v) => !v)}>
            <Settings2 size={16} />
          </IconButton>
          <IconButton label={large ? "退出结构全屏" : "放大结构"} onClick={() => setLarge((v) => !v)}>
            <Expand size={16} />
          </IconButton>
        </div>
      </div>
      <div className="molecule-stage">
        <div
          ref={mount}
          className="mol-mount"
          style={{ visibility: state === "ready" && loadedKey === key ? "visible" : "hidden" }}
          data-candidate={label}
        />
        {state !== "ready" && (
          <div className="structure-placeholder">
            <Empty loading={state === "loading"}>
              {state === "loading"
                ? "正在读取真实预测结构"
                : state === "empty"
                  ? "这个候选尚无预测结构"
                  : "三维预览暂不可用，可打开原始结构"}
            </Empty>
          </div>
        )}
        <div className="structure-caption">
          <span>
            <i />
            {tierLabel} · {label}
          </span>
          {cifRelpath && (
            <a href={assetUrl(cifRelpath)} target="_blank" rel="noreferrer">
              原始结构
              <ExternalLink size={12} />
            </a>
          )}
        </div>
      </div>
    </div>
  );
}
