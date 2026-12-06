export type Architecture = "A" | "B" | "C";

export type DietaryRequirement =
  | "vegan"
  | "vegetarian"
  | "gluten_free";

export type DietaryDecision =
  | "Suitable"
  | "Not suitable"
  | "Uncertain";

export interface AnalysisResult {
  architecture: Architecture;
  dietary_requirement: DietaryRequirement;
  decision: DietaryDecision | null;
  explanation: string;
  evidence: string[];
  inference_status: "Success" | "Failed";
  inference_time_seconds: number;
  model_id: string;
  model_revision: string;
  details: Record<string, unknown> & {
    ocr_text?: string;
    word_boxes?: {
      text: string;
      confidence: number;
      left: number;
      top: number;
      width: number;
      height: number;
    }[];
    error?: string | null;
  };
}

export async function analyzeLabel(
  image: File,
  requirement: DietaryRequirement,
  approach: Architecture
): Promise<AnalysisResult> {
  const formData = new FormData();

  formData.append("image", image, image.name);
  formData.append("requirement", requirement);
  formData.append("approach", approach);

  const response = await fetch("/api/analyze", {
    method: "POST",
    body: formData,
    cache: "no-store",
  });

  const result = await response.json();

  if (!response.ok) {
    throw new Error(
      typeof result?.error === "string"
        ? result.error
        : "Unable to analyze the food label."
    );
  }

  if (
    !result ||
    result.architecture !== approach ||
    result.dietary_requirement !== requirement ||
    typeof result.explanation !== "string" ||
    !Array.isArray(result.evidence) ||
    !result.evidence.every(
      (item: unknown) => typeof item === "string"
    ) ||
    typeof result.inference_time_seconds !== "number" ||
    !["Success", "Failed"].includes(result.inference_status) ||
    !["Suitable", "Not suitable", "Uncertain", null].includes(
      result.decision
    ) ||
    (result.inference_status === "Success" &&
      result.decision === null)
  ) {
    throw new Error("Invalid analysis response.");
  }

  return result as AnalysisResult;
}
