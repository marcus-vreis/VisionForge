import { describe, expect, it } from "vitest";
import {
  DETECTION_MODELS,
  buildDetectionDataPayload,
  buildDetectionPayload,
  detectionFiltersBlocked,
  detectionFiltersNeedFolder,
  detectionFormFromPayload,
  detectionKfoldNeedsFolder,
  buildDetectionTrainingPayload,
  defaultModelForBackend,
  isValidModelForBackend,
  makeDefaultDetectionForm,
  makeDefaultDetectionTraining,
} from "./detection-models";

describe("detection-models", () => {
  it("says the K-fold needs a folder only for a data.yaml source (ADR-270)", () => {
    const form = makeDefaultDetectionForm();
    expect(detectionKfoldNeedsFolder(form)).toBe(false);
    form.data.source = "yaml";
    expect(detectionKfoldNeedsFolder(form)).toBe(true);
  });

  it("defaults to the first model of each backend", () => {
    expect(defaultModelForBackend("ultralytics")).toBe("yolo11n");
    expect(defaultModelForBackend("torchvision")).toBe("fasterrcnn_resnet50_fpn");
  });

  it("validates membership per backend", () => {
    expect(isValidModelForBackend("ultralytics", "yolov8s")).toBe(true);
    expect(isValidModelForBackend("ultralytics", "fasterrcnn_resnet50_fpn")).toBe(
      false,
    );
    expect(isValidModelForBackend("torchvision", "ssd300_vgg16")).toBe(true);
    expect(isValidModelForBackend("torchvision", "yolo11n")).toBe(false);
  });

  it("has no model shared across backends", () => {
    const u = new Set(DETECTION_MODELS.ultralytics.map((m) => m.value));
    const overlap = DETECTION_MODELS.torchvision.filter((m) => u.has(m.value));
    expect(overlap).toEqual([]);
  });

  it("offers every YOLO family including YOLO26", () => {
    const u = DETECTION_MODELS.ultralytics.map((m) => m.value);
    for (const name of [
      "yolov8n",
      "yolov9c",
      "yolov10b",
      "yolo11n",
      "yolo12m",
      "yolo26n",
      "yolo26x",
      "rtdetr-l",
    ]) {
      expect(u).toContain(name);
    }
  });

  it("keeps yolo11n as the explicit ultralytics default despite list order", () => {
    expect(DETECTION_MODELS.ultralytics[0].value).toBe("yolo26n");
    expect(defaultModelForBackend("ultralytics")).toBe("yolo11n");
  });

  it("maps the auto_augment 'none' sentinel to null in the payload", () => {
    const t = makeDefaultDetectionTraining();
    t.augmentation.auto_augment = "none";
    const payload = buildDetectionTrainingPayload(t) as {
      augmentation: { auto_augment: unknown };
    };
    expect(payload.augmentation.auto_augment).toBeNull();
  });

  it("forwards a real auto_augment value unchanged", () => {
    const payload = buildDetectionTrainingPayload(
      makeDefaultDetectionTraining(),
    ) as { augmentation: { auto_augment: unknown }; optimizer: string };
    expect(payload.augmentation.auto_augment).toBe("randaugment");
    expect(payload.optimizer).toBe("auto");
  });

  it("defaults to the folder dataset source", () => {
    const form = makeDefaultDetectionForm();
    expect(form.data.source).toBe("folder");
    expect(form.data.data_yaml).toBe("");
  });

  it("sends only base_dir in folder mode", () => {
    const payload = buildDetectionDataPayload({
      source: "folder",
      base_dir: "/data/yolo",
      data_yaml: "/ignored.yaml",
      image_size: 640,
      preprocessing: [],
    }, "ultralytics");
    expect(payload).toEqual({
      base_dir: "/data/yolo",
      image_size: 640,
      preprocessing: { steps: [] },
    });
    expect(payload).not.toHaveProperty("data_yaml");
  });

  it("sends only data_yaml in yaml mode", () => {
    const payload = buildDetectionDataPayload({
      source: "yaml",
      base_dir: "/ignored",
      data_yaml: "/data/data.yaml",
      image_size: 512,
      preprocessing: [],
    }, "ultralytics");
    expect(payload).toEqual({
      data_yaml: "/data/data.yaml",
      image_size: 512,
      preprocessing: { steps: [] },
    });
    expect(payload).not.toHaveProperty("base_dir");
  });
});

describe("detection-models · YAML round-trip (ADR-059 header)", () => {
  it("formFromPayload(export payload) reproduces the form", async () => {
    const {
      detectionFormFromPayload,
      makeDefaultDetectionForm,
      buildDetectionDataPayload,
      buildDetectionTrainingPayload,
    } = await import("./detection-models");
    const form = makeDefaultDetectionForm();
    form.name = "det_rt";
    form.model.num_classes = 3;
    form.data.source = "yaml";
    form.data.data_yaml = "C:/ds/data.yaml";
    form.training.epochs = 25;
    form.training.optimizer = "AdamW";
    form.training.augmentation.mosaic = 0.5;
    form.training.augmentation.auto_augment = "none";

    const payload = {
      name: form.name,
      model: { ...form.model },
      data: buildDetectionDataPayload(form.data, form.model.backend),
      training: buildDetectionTrainingPayload(form.training),
    };
    const roundTripped = detectionFormFromPayload(payload);
    expect(roundTripped).toEqual(form);
  });

  it("derives source=folder and falls back on an invalid backend/model pair", async () => {
    const { detectionFormFromPayload } = await import("./detection-models");
    const form = detectionFormFromPayload({
      name: "x",
      model: { backend: "torchvision", name: "yolo11n" },
      data: { base_dir: "C:/ds", image_size: 640 },
    });
    expect(form.data.source).toBe("folder");
    expect(form.model.name).toBe("fasterrcnn_resnet50_fpn");
  });
});

describe("preprocessing na payload de detecção", () => {
  it("envia a pipeline no formato plano que o backend espera", () => {
    const form = makeDefaultDetectionForm();
    form.data.base_dir = "datasets/coffee";
    form.data.preprocessing = [
      { kind: "grayscale", params: {} },
      { kind: "gaussian_blur", params: { radius: 2 } },
    ];

    const payload = buildDetectionDataPayload(form.data, form.model.backend) as {
      preprocessing: { steps: Record<string, unknown>[] };
    };

    expect(payload.preprocessing.steps).toEqual([
      { kind: "grayscale" },
      { kind: "gaussian_blur", radius: 2 },
    ]);
  });

  it("manda uma pipeline vazia quando não há filtros, e o backend não copia nada", () => {
    const form = makeDefaultDetectionForm();
    form.data.base_dir = "datasets/coffee";

    const payload = buildDetectionDataPayload(form.data, form.model.backend) as {
      preprocessing: { steps: unknown[] };
    };

    expect(payload.preprocessing.steps).toEqual([]);
  });
});

/** The combinations of TestFiltersNeedBaseDir (tests/utils/test_detection_config.py). */
describe("filters need the dataset folder (ADR-084)", () => {
  const data_yaml = "C:/ds/data.yaml";
  const base_dir = "C:/ds";
  const steps = [{ kind: "gaussian_blur", radius: 2 }];
  const sentSteps = (form: ReturnType<typeof makeDefaultDetectionForm>) =>
    (buildDetectionPayload(form).data as { preprocessing: { steps: unknown[] } }).preprocessing.steps;

  it.each([
    ["ultralytics", { data_yaml }, true],
    ["ultralytics", { data_yaml, base_dir }, true],
    ["ultralytics", { base_dir }, false],
    ["torchvision", { data_yaml }, true],
    ["torchvision", { data_yaml, base_dir }, false],
    ["torchvision", { base_dir }, false],
  ] as const)("refuses what the server refuses: %s over %o is %s", (backend, sources, refused) => {
    expect(detectionFiltersNeedFolder(backend, sources)).toBe(refused);
  });

  it.each(["ultralytics", "torchvision"] as const)(
    "%s: a data.yaml leaves the filters out of the payload and in the form",
    (backend) => {
      const form = makeDefaultDetectionForm();
      form.model = { ...form.model, backend, name: defaultModelForBackend(backend) };
      form.data = {
        ...form.data, base_dir, data_yaml,
        preprocessing: [{ kind: "gaussian_blur", params: { radius: 2 } }],
      };
      expect(detectionFiltersBlocked(form)).toBe(false);
      expect(sentSteps(form)).toEqual(steps);

      form.data.source = "yaml";
      expect(detectionFiltersBlocked(form)).toBe(true);
      expect(sentSteps(form)).toEqual([]);
      expect(form.data.preprocessing).toHaveLength(1);

      form.data.source = "folder";
      expect(sentSteps(form)).toEqual(steps);
    },
  );

  it("an imported config with both sources and filters is sent without them, and keeps them", () => {
    const form = detectionFormFromPayload({
      model: { backend: "ultralytics", name: "yolo11n" },
      data: { data_yaml, base_dir, preprocessing: { steps } },
    });
    expect(buildDetectionPayload(form).data).toEqual({
      image_size: 640, data_yaml, preprocessing: { steps: [] },
    });
    form.data.source = "folder";
    expect(buildDetectionPayload(form).data).toEqual({
      image_size: 640, base_dir, preprocessing: { steps },
    });
  });
});

describe("detection-models · import keeps fields without a control", () => {
  const imported = {
    name: "d",
    model: { backend: "ultralytics", name: "yolo11s", num_classes: 20, pretrained: true },
    data: { data_yaml: "voc.yaml", image_size: 640, cache: true },
    training: { epochs: 3, future_knob: 1 },
    output: { models_dir: "out/models" },
  };

  it("sends them, and the form still wins on what it edits", () => {
    const form = detectionFormFromPayload(imported);
    form.training.epochs = 7;
    const payload = buildDetectionPayload(form);
    expect(payload.training).toMatchObject({ epochs: 7, future_knob: 1 });
    expect(payload.data).toMatchObject({ data_yaml: "voc.yaml", cache: true });
    expect(payload.output).toEqual({ models_dir: "out/models" });
    expect(payload).not.toHaveProperty("imported");
  });

  it("a form that never imported sends only its own sections", () => {
    expect(Object.keys(buildDetectionPayload(makeDefaultDetectionForm())).sort()).toEqual(["data", "model", "name", "training"]);
  });
});

describe("detection-models · import keeps data.preprocessing", () => {
  it("rebuilds the steps from the schema-flat payload and sends them back", () => {
    const form = detectionFormFromPayload({
      data: {
        base_dir: "x",
        preprocessing: { steps: [{ kind: "clahe", clip_limit: 3 }] },
      },
    });
    expect(form.data.preprocessing).toEqual([
      { kind: "clahe", params: { clip_limit: 3 } },
    ]);
    const payload = buildDetectionPayload(form) as {
      data: { preprocessing: unknown };
    };
    expect(payload.data.preprocessing).toEqual({
      steps: [{ kind: "clahe", clip_limit: 3 }],
    });
  });
});
