// SPDX-License-Identifier: Elastic-2.0
// Copyright (c) 2026 ClaymoreLab
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SettingsDialog } from "@/components/settings/settings-dialog";

const queryMocks = vi.hoisted(() => ({
  saveMappings: vi.fn(),
}));

const config = {
  mode: "custom" as const,
  effective: {
    source: "custom",
    baseUrl: "http://127.0.0.1:3000/v1",
    apiKeyPreview: "sk-local",
    configured: true,
  },
  niffler: {
    baseUrl: "https://niffler.example.com",
    apiKeyPreview: "sk-niffler",
    configured: false,
    defaults: {
      text: "text-model",
      vision: "vision-model",
      image: "image-model",
      video: "video-model",
      audio: "audio-model",
    },
    overrides: {
      COGNEE_LLM_MODEL: "cognee-model",
      HERMES_MODEL: "text-model",
      GLOBAL_VIDEO_IDENTITY_DETECTOR_MODEL: "vision-model",
      "DC-image": "image-model",
    },
    embedding: {
      model: "embedding-model",
      dimensions: 1024,
      batchSize: 10,
    },
  },
  custom: {
    baseUrl: "http://127.0.0.1:3000/v1",
    adminBaseUrl: "http://127.0.0.1:3000",
    apiKeyPreview: "sk-local",
    configured: true,
    tokenName: "DramaClaw",
    tokenId: "1",
  },
  mediaRelay: {
    source: "local",
    provider: "",
    ttlSeconds: 3600,
    endpoint: "",
    bucket: "",
    accessKeyIdPreview: "",
    accessKeySecretPreview: "",
    configured: false,
  },
};

function mutation(mutateAsync = vi.fn()) {
  return { mutateAsync, isPending: false };
}

function lastMappingPayload(): Record<string, Record<string, string>> {
  const calls = queryMocks.saveMappings.mock.calls;
  return calls[calls.length - 1]?.[0] as Record<string, Record<string, string>>;
}

vi.mock("@/lib/queries/model-gateway", () => ({
  useModelGatewayConfig: () => ({ data: { ok: true, data: config }, isLoading: false }),
  useFetchNifflerModels: () => mutation(),
  useNifflerApiKeys: () => ({
    data: {
      ok: true,
      data: {
        keys: [{ id: "key-1", name: "Desktop", status: "active", keyPreview: "sk-niffler", selected: true }],
      },
    },
    isError: false,
    isFetched: true,
    isFetching: false,
    refetch: vi.fn(),
  }),
  useSelectNifflerApiKey: () => mutation(),
  useProbeNifflerEmbedding: () => mutation(),
  useSaveNifflerConnection: () => mutation(),
  useSaveNifflerMappings: () => mutation(queryMocks.saveMappings),
  useSaveNifflerEmbedding: () => mutation(),
  useInitCustomNewApi: () => mutation(),
  useSaveCustomChannel: () => mutation(),
  useSaveCustomChannelsBatch: () => mutation(),
  useSaveEmbeddingModel: () => mutation(),
  useSaveMediaModels: () => mutation(),
  useSaveProviderChannels: () => mutation(),
  useSaveMediaRelayConfig: () => mutation(),
  useSyncProviderChannel: () => mutation(),
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: Record<string, unknown>) => {
      const translations: Record<string, string> = {
        "settings.title": "Settings",
        "settings.close": "Close",
        "settings.navigationLabel": "Settings navigation",
        "settings.pages.models": "Models",
        "settings.pages.storage": "Storage",
        "settings.modelConfig.title": "Model configuration",
        "settings.modelConfig.description": "Configure Niffler models.",
        "settings.modelConfig.gatewayWarningIconLabel": "Niffler is not configured",
        "settings.modelConfig.gatewayNotConfiguredImpact": "Configure Niffler before generating content.",
        "settings.modelConfig.niffler.description": "Use Niffler.",
        "settings.modelConfig.niffler.connectionTitle": "Niffler connection",
        "settings.modelConfig.niffler.connectionHint": "Choose the signed-in API key.",
        "settings.modelConfig.niffler.notConnected": "Not connected",
        "settings.modelConfig.niffler.refreshKeys": "Refresh keys",
        "settings.modelConfig.niffler.refreshModels": "Get models",
        "settings.modelConfig.niffler.connectionSave": "Save connection",
        "settings.modelConfig.niffler.tabs.cognee": "XiaLiao · Novel Knowledge Base",
        "settings.modelConfig.niffler.tabs.text": "Text Understanding & Generation",
        "settings.modelConfig.niffler.tabs.vision": "Vision Understanding Models",
        "settings.modelConfig.niffler.tabs.media": "Image / Video / Audio Generation Models",
        "settings.modelConfig.featureModels.cogneeDescription": "Cognee description",
        "settings.modelConfig.featureModels.features.COGNEE": "Cognee LLM",
        "settings.modelConfig.featureModels.saveRow": "Save Cognee",
        "settings.modelConfig.embeddingModel.title": "Embedding",
        "settings.modelConfig.embeddingModel.description": "Embedding description",
        "settings.modelConfig.embeddingModel.colDimension": "Dimension",
        "settings.modelConfig.embeddingModel.batchSizePlaceholder": "Batch size",
        "settings.modelConfig.embeddingModel.dimensionWarning": "Dimension warning",
        "settings.modelConfig.embeddingModel.save": "Save embedding",
        "settings.modelConfig.niffler.probe": "Probe dimension",
        "settings.modelConfig.niffler.embeddingCompatible": "Embedding compatible",
        "settings.modelConfig.niffler.catalogWaiting": "Catalog waiting",
        "settings.modelConfig.featureModels.applyToAll": "Apply to all",
        "settings.modelConfig.featureModels.save": "Save mapping",
        "settings.modelConfig.featureModels.visionRequiredHint": "Vision hint",
        "settings.modelConfig.niffler.mediaDescription": "Media description",
        "settings.modelConfig.niffler.optionalMediaWarning": "Optional media warning",
        "settings.modelConfig.mediaModels.save": "Save media",
        "settings.modelConfig.niffler.useCategoryDefault": "Use category default",
        "settings.modelConfig.niffler.notConfigured": "Not configured",
        "settings.modelConfig.niffler.noCategoryModels": "No matching models",
        "settings.modelConfig.niffler.noApiKey": "No API key",
        "settings.modelConfig.requestFailed": "Request failed",
      };
      if (key === "settings.statusConfigured") return `${String(options?.page)} configured`;
      if (key === "settings.statusNotConfigured") return `${String(options?.page)} not configured`;
      return translations[key] ?? key;
    },
  }),
}));

vi.mock("@/components/ui/dialog", () => ({
  Dialog: ({ children }: React.PropsWithChildren) => <>{children}</>,
  DialogContent: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  DialogHeader: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  DialogTitle: ({ children }: React.PropsWithChildren) => <h1>{children}</h1>,
  DialogClose: ({ children }: React.PropsWithChildren) => <>{children}</>,
}));

vi.mock("@/components/ui/scroll-area", () => ({
  ScrollArea: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
}));

vi.mock("@/components/ui/button", () => ({
  Button: ({ children, ...props }: React.ComponentProps<"button">) => (
    <button type="button" {...props}>{children}</button>
  ),
}));

vi.mock("@/components/ui/input", () => ({
  Input: (props: React.ComponentProps<"input">) => <input {...props} />,
}));

vi.mock("@/components/ui/label", () => ({
  Label: ({ children, ...props }: React.ComponentProps<"label">) => <label {...props}>{children}</label>,
}));

vi.mock("@/components/ui/select", () => ({
  Select: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  SelectTrigger: ({ children, id }: React.PropsWithChildren<{ id?: string }>) => <button id={id}>{children}</button>,
  SelectValue: ({ children, placeholder }: React.PropsWithChildren<{ placeholder?: string }>) => <span>{children ?? placeholder}</span>,
  SelectContent: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  SelectItem: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
}));

describe("Niffler model configuration tabs", () => {
  beforeEach(() => {
    queryMocks.saveMappings.mockReset();
    queryMocks.saveMappings.mockResolvedValue({ ok: true });
    window.localStorage.clear();
    window.scrollTo = vi.fn();
  });

  it("hides Local NewAPI and treats a historical custom mode as missing Niffler setup", () => {
    render(<SettingsDialog open onOpenChange={vi.fn()} />);

    expect(screen.queryByText(/Local NewAPI/i)).not.toBeInTheDocument();
    expect(screen.getByText("Niffler connection")).toBeInTheDocument();
    expect(screen.getByLabelText("Models not configured")).toBeInTheDocument();
    expect(screen.getByText("Configure Niffler before generating content.")).toBeInTheDocument();
  });

  it("defaults to Cognee, switches tabs with the keyboard, and preserves draft state", async () => {
    const user = userEvent.setup();
    render(<SettingsDialog open onOpenChange={vi.fn()} />);

    const cogneeTab = screen.getByRole("tab", { name: "XiaLiao · Novel Knowledge Base" });
    expect(cogneeTab).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Cognee description")).toBeInTheDocument();
    expect(screen.queryByText("Vision hint")).not.toBeInTheDocument();

    const dimension = screen.getByPlaceholderText("Dimension");
    fireEvent.change(dimension, { target: { value: "2048" } });
    expect(dimension).toHaveValue(2048);

    cogneeTab.focus();
    await user.keyboard("{ArrowRight}{Enter}");
    expect(screen.getByRole("tab", { name: "Text Understanding & Generation" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("Catalog waiting")).toBeInTheDocument();

    await user.click(cogneeTab);
    expect(screen.getByPlaceholderText("Dimension")).toHaveValue(2048);
  });

  it("keeps each model tab save request scoped to its own mapping section", async () => {
    const user = userEvent.setup();
    render(<SettingsDialog open onOpenChange={vi.fn()} />);

    await user.click(screen.getByRole("button", { name: "Save Cognee" }));
    expect(queryMocks.saveMappings).toHaveBeenLastCalledWith({
      defaults: {},
      overrides: { COGNEE_LLM_MODEL: "cognee-model" },
    });

    await user.click(screen.getByRole("tab", { name: "Text Understanding & Generation" }));
    await user.click(screen.getByRole("button", { name: "Save mapping" }));
    expect(queryMocks.saveMappings).toHaveBeenLastCalledWith(expect.objectContaining({
      defaults: { text: "text-model" },
      overrides: expect.objectContaining({ HERMES_MODEL: "text-model" }),
    }));
    expect(lastMappingPayload().defaults).not.toHaveProperty("vision");
    expect(lastMappingPayload().overrides).not.toHaveProperty("GLOBAL_VIDEO_IDENTITY_DETECTOR_MODEL");

    await user.click(screen.getByRole("tab", { name: "Vision Understanding Models" }));
    await user.click(screen.getByRole("button", { name: "Save mapping" }));
    expect(queryMocks.saveMappings).toHaveBeenLastCalledWith(expect.objectContaining({
      defaults: { vision: "vision-model" },
      overrides: expect.objectContaining({ GLOBAL_VIDEO_IDENTITY_DETECTOR_MODEL: "vision-model" }),
    }));
    expect(lastMappingPayload().defaults).not.toHaveProperty("text");

    await user.click(screen.getByRole("tab", { name: "Image / Video / Audio Generation Models" }));
    await user.click(screen.getByRole("button", { name: "Save media" }));
    expect(queryMocks.saveMappings).toHaveBeenLastCalledWith(expect.objectContaining({
      defaults: {
        image: "image-model",
        video: "video-model",
        audio: "audio-model",
      },
    }));
  });
});
