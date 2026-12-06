"use client";

import { useEffect, useState } from "react";
import { analyzeLabel, type AnalysisResult, type DietaryRequirement } from "./lib/analyze";

type Approach = "A" | "B" | "C";

function supportedRequirement(value: string): DietaryRequirement | null {
  if (value === "gluten") return "gluten_free";
  if (value === "vegan" || value === "vegetarian") return value;
  return null;
}

const requirements = [
  { value: "peanut", label: "Peanut allergy" },
  { value: "milk", label: "Milk allergy" },
  { value: "gluten", label: "Gluten-free" },
  { value: "vegan", label: "Vegan" },
  { value: "vegetarian", label: "Vegetarian" },
  { value: "low-sodium", label: "Low sodium" },
  { value: "low-sugar", label: "Low sugar" },
  { value: "no-added-sugar", label: "No added sugar" },
];

const approaches: { value: Approach; name: string; description: string }[] = [
  {
    value: "A",
    name: "End-to-End VLM",
    description: "Analyzes the image directly using a vision-language model.",
  },
  {
    value: "B",
    name: "OCR + LLM",
    description: "Extracts label text using OCR, then analyzes the text using an LLM.",
  },
  {
    value: "C",
    name: "Structured Extraction + Rules",
    description: "Extracts structured information and applies dietary rules.",
  },
];

function ResultCard({ result }: { result: AnalysisResult }) {
  const details = approaches.find((item) => item.value === result.architecture)!;
  const failed = result.inference_status === "Failed";
  const decision = failed ? "Analysis failed" : result.decision;
  const decisionColor = failed || decision === "Not suitable"
    ? "text-red-700"
    : decision === "Suitable"
      ? "text-green-700"
      : "text-amber-700";
  const ruleId = result.details?.rule_id;
  const fallbackUsed = result.details?.fallback_used;

  const ocrText = result.architecture === "B"
    ? result.details?.ocr_text
    : undefined;

  const wordBoxes = result.architecture === "B"
    ? result.details?.word_boxes
    : undefined;

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold text-gray-900">
          Approach {result.architecture}: {details.name}
        </h3>
        <span className={`rounded-full px-3 py-1 text-xs font-medium ${
          failed ? "bg-red-100 text-red-800" : "bg-green-100 text-green-800"
        }`}>
          {failed ? "Inference failed" : "Inference complete"}
        </span>
      </div>

      <p className="mt-3 text-sm text-gray-500">
        {details.description}
      </p>

      <div className="mt-5 rounded-lg bg-gray-50 p-4">
        <p className="text-xs font-medium uppercase tracking-wide text-gray-500">
          Result
        </p>
        <p className={`mt-1 text-xl font-bold ${decisionColor}`}>
          {decision}
        </p>
        {failed && (
          <p className="mt-2 text-sm text-red-700">
            No reliable dietary decision was produced. Please try again.
          </p>
        )}
      </div>

      <div className="mt-5">
        <h4 className="font-medium text-gray-900">Explanation</h4>
        <p className="mt-2 text-sm leading-6 text-gray-600">
          {result.explanation || "No explanation returned."}
        </p>
      </div>

        {result.architecture === "B" && (
          <div className="mt-5">
            <h4 className="font-medium text-gray-900">OCR Extracted Text</h4>
            <p className="mt-2 whitespace-pre-wrap rounded-lg bg-gray-50 p-3 text-sm text-gray-700">
              {typeof ocrText === "string" && ocrText
                ? ocrText
                : "No readable text was detected."}
            </p>

            <h4 className="mt-4 font-medium text-gray-900">
              OCR Word Boxes ({wordBoxes?.length ?? 0})
            </h4>
            {wordBoxes && wordBoxes.length > 0 ? (
              <div className="mt-2 max-h-60 overflow-auto rounded-lg border border-gray-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-gray-100">
                    <tr>
                      <th className="p-2">Word</th>
                      <th className="p-2">Confidence</th>
                      <th className="p-2">Position</th>
                      <th className="p-2">Size</th>
                    </tr>
                  </thead>
                  <tbody>
                    {wordBoxes.map((word, index) => (
                      <tr key={index} className="border-t border-gray-100">
                        <td className="p-2">{word.text}</td>
                        <td className="p-2">{word.confidence.toFixed(0)}%</td>
                        <td className="p-2">{word.left}, {word.top}</td>
                        <td className="p-2">{word.width} × {word.height}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-2 text-sm text-gray-500">
                No word boxes were returned.
              </p>
            )}
          </div>
        )}

      <div className="mt-5">
        <h4 className="font-medium text-gray-900">Supporting Evidence</h4>
        {!failed && result.evidence.length > 0 ? (
          <ul className="mt-2 list-disc space-y-1 rounded-lg bg-gray-50 py-3 pl-8 pr-3 text-sm text-gray-600">
            {result.evidence.map((item, index) => (
              <li key={index}>{item}</li>
            ))}
          </ul>
        ) : (
          <p className="mt-2 rounded-lg bg-gray-50 p-3 text-sm text-gray-500">
            {failed ? "Evidence not displayed because inference failed." : "No supporting evidence was returned."}
          </p>
        )}
      </div>

      <div className="mt-5 border-t border-gray-200 pt-4 text-xs leading-6 text-gray-500">
        <p>Inference time: {result.inference_time_seconds.toFixed(2)} s</p>
        <p>Model: {result.model_id}</p>
        {result.architecture === "C" && typeof ruleId === "string" && (
          <p>Rule: {ruleId}</p>
        )}
        {result.architecture === "C" && typeof fallbackUsed === "boolean" && (
          <p>LLM fallback: {fallbackUsed ? "Used" : "Not used"}</p>
        )}
      </div>
    </div>
  );
}

export default function Home() {
  const [image, setImage] = useState<string | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [requirement, setRequirement] = useState("");
  const [approach, setApproach] = useState<Approach | "compare">("A");
  const [results, setResults] = useState<AnalysisResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    return () => {
      if (image) URL.revokeObjectURL(image);
    };
  }, [image]);

  function handleImageUpload(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file || loading) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {
      setUploadError("Please upload a JPG, JPEG, or PNG image.");
      event.target.value = "";
      return;
    }
    if (file.size === 0 || file.size > 10 * 1024 * 1024) {
      setUploadError("Please upload a nonempty image of at most 10 MB.");
      event.target.value = "";
      return;
    }
    setImage(URL.createObjectURL(file));
    setImageFile(file);
    setResults([]);
    setUploadError("");
    setError("");
  }

  async function handleAnalyze() {
    const normalizedRequirement = supportedRequirement(requirement);
    if (!imageFile || !normalizedRequirement || loading) return;

    setLoading(true);
    setResults([]);
    setError("");

    try {
      const selectedApproaches: Approach[] =
        approach === "compare" ? ["A", "B", "C"] : [approach];

      const responses = await Promise.all(
        selectedApproaches.map(async (item): Promise<AnalysisResult> => {
          try {
            return await analyzeLabel(imageFile, normalizedRequirement, item);
          } catch (err) {
            return {
              architecture: item,
              dietary_requirement: normalizedRequirement,
              decision: null,
              explanation: err instanceof Error ? err.message : "Analysis failed.",
              evidence: [],
              inference_status: "Failed",
              inference_time_seconds: 0,
              model_id: "Unavailable",
              model_revision: "",
              details: {
                error: err instanceof Error ? err.message : "Analysis failed.",
              },
            };
          }
        })
      );

      setResults(responses);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to analyze the food label.");
    } finally {
      setLoading(false);
    }
}

  function handleReset() {
    if (loading) return;
    setImage(null);
    setImageFile(null);
    setRequirement("");
    setApproach("A");
    setResults([]);
    setUploadError("");
    setError("");
  }

  const selectedRequirement = requirements.find((item) => item.value === requirement);
  const canAnalyze = Boolean(imageFile && supportedRequirement(requirement) && !loading);

  return (
    <main className="min-h-screen bg-gray-50">
      {/* Navigation */}
      <nav className="border-b border-gray-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-5">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-green-800">
              LabelLens
            </h1>
            <p className="text-xs text-gray-500">
              Food Label Checker
            </p>
          </div>

          <span className="rounded-full bg-green-50 px-3 py-1 text-xs font-medium text-green-800">
            Research Demo
          </span>
        </div>
      </nav>

      <div className="mx-auto max-w-3xl px-6 py-12">

        {/* Introduction */}
        <section className="mb-10">
          <p className="mb-3 text-sm font-semibold uppercase tracking-wider text-green-700">
            Food Label Analysis
          </p>

          <h2 className="text-4xl font-bold tracking-tight text-gray-900 sm:text-5xl">
            Know what&apos;s in your food.
          </h2>

          <p className="mt-4 max-w-xl leading-7 text-gray-600">
            Upload a food label and check whether it meets
            your dietary requirements. Get an explanation
            and supporting evidence from the label.
          </p>
        </section>

        {/* Upload */}
        <section className="rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
          <div className="mb-5">
            <span className="text-sm font-medium text-green-700">
              STEP 01
            </span>
            <h3 className="mt-1 text-xl font-semibold text-gray-900">
              Upload your food label
            </h3>
            <p className="mt-1 text-sm text-gray-500">
              Upload a clear picture of the ingredient list, including any allergen or precautionary statements.
            </p>
          </div>

          {!image ? (
            <label className="flex min-h-52 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-gray-300 bg-gray-50 px-5 py-8 text-center transition hover:border-green-600 hover:bg-green-50">
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full bg-green-100 text-2xl text-green-800">
                ↑
              </div>

              <span className="font-semibold text-gray-800">
                Click to upload your image
              </span>

              <span className="mt-2 text-sm text-gray-500">
                JPG, JPEG or PNG · Maximum 10 MB
              </span>

              <input
                type="file"
                accept="image/jpeg,image/png"
                onChange={handleImageUpload}
                disabled={loading}
                className="hidden"
              />
            </label>
          ) : (
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-4">
              <div className="mb-3 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-sm font-medium text-gray-800">
                    Uploaded image
                  </p>
                  <p className="truncate text-xs text-gray-500">
                    {imageFile?.name}
                  </p>
                </div>

                <button
                  onClick={handleReset}
                  disabled={loading}
                  className="shrink-0 disabled:opacity-50 text-sm font-medium text-red-600 hover:text-red-800"
                >
                  Remove
                </button>
              </div>

              {/* eslint-disable-next-line @next/next/no-img-element -- Local uploaded blob preview. */}
              <img
                src={image}
                alt="Uploaded food label"
                className="mx-auto max-h-80 rounded-lg object-contain"
              />

              <p className="mt-3 text-center text-sm font-medium text-green-700">
                Image uploaded successfully
              </p>
            </div>
          )}

          {uploadError && (
            <p role="alert" className="mt-3 text-sm text-red-600">{uploadError}</p>
          )}
        </section>

        {/* Requirement */}
        <section className="mt-6 rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
          <span className="text-sm font-medium text-green-700">
            STEP 02
          </span>

          <h3 className="mt-1 text-xl font-semibold text-gray-900">
            Select your dietary requirement
          </h3>

          <p className="mb-4 mt-1 text-sm text-gray-500">
            What would you like to check this product for?
          </p>

          <select
            value={requirement}
            disabled={loading}
            onChange={(event) => {
              setRequirement(event.target.value);
              setResults([]);
              setError("");
            }}
            className="w-full rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-800 outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
          >
            <option value="">Choose a requirement</option>
            {requirements.map((item) => (
              <option key={item.value} value={item.value} disabled={!supportedRequirement(item.value)}>
                {item.label}{!supportedRequirement(item.value) ? " (not supported yet)" : ""}
              </option>
            ))}
          </select>
        </section>

        {/* Approach */}
        <section className="mt-6 rounded-2xl border border-gray-200 bg-white p-6 shadow-sm">
          <span className="text-sm font-medium text-green-700">
            STEP 03
          </span>

          <h3 className="mt-1 text-xl font-semibold text-gray-900">
            Choose an analysis approach
          </h3>

          <p className="mb-4 mt-1 text-sm text-gray-500">
            Choose between three different food-label analysis approaches.
          </p>

          <div className="space-y-3">
            <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-gray-200 p-4 transition hover:border-green-500">
              <input
                type="radio"
                name="approach"
                value="compare"
                checked={approach === "compare"}
                onChange={() => {
                  setApproach("compare");
                  setResults([]);
                  setError("");
                }}
                className="mt-1 accent-green-700"
              />
              <div>
                <p className="font-semibold text-gray-900">
                  Compare all three approaches
                </p>
                <p className="mt-1 text-sm text-gray-500">
                  Run all three approaches and compare their results side by side.
                </p>
              </div>
            </label>

            {approaches.map((item) => (
              <label
                key={item.value}
                className="flex cursor-pointer items-start gap-3 rounded-lg border border-gray-200 p-4 transition hover:border-green-500"
              >
                <input
                  type="radio"
                  name="approach"
                  value={item.value}
                  checked={approach === item.value}
                  disabled={loading}
                  onChange={() => {
                    setApproach(item.value);
                    setResults([]);
                    setError("");
                  }}
                  className="mt-1 accent-green-700"
                />

                <div>
                  <p className="font-semibold text-gray-900">
                    Approach {item.value}: {item.name}
                  </p>
                  <p className="mt-1 text-sm text-gray-500">
                    {item.description}
                  </p>
                </div>
              </label>
            ))}
          </div>
        </section>

        {/* Analyze */}
        <button
          onClick={handleAnalyze}
          disabled={!canAnalyze}
          aria-busy={loading}
          className="mt-8 w-full rounded-xl bg-green-800 px-6 py-4 font-semibold text-white shadow-sm transition hover:bg-green-900 disabled:cursor-not-allowed disabled:bg-gray-300"
        >
          {loading ? "Analyzing Food Label…" : "Analyze Food Label →"}
        </button>

        {!image || !requirement ? (
          <p className="mt-3 text-center text-xs text-gray-400">
            Upload an image and select a dietary requirement to continue.
          </p>
        ) : null}

        {loading && (
          <p role="status" className="mt-3 text-center text-sm text-green-800">
            {approach === "compare"
            ? "Running all three approaches. This may take several minutes."
            : `Running Approach ${approach}. Analysis may take a minute or longer.`}
          </p>
        )}
        {error && (
          <p role="alert" className="mt-3 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">{error}</p>
        )}

        {/* Results */}
        {results.length > 0 && (
          <section className="mt-12">
            <div className="mb-6">
              <span className="text-sm font-medium text-green-700">
                ANALYSIS
              </span>

              <h2 className="mt-1 text-3xl font-bold text-gray-900">
                Analysis Results
              </h2>

              <p className="mt-2 text-sm text-gray-600">
                Requirement: {selectedRequirement?.label}
              </p>
            </div>

            <div className="mb-5 rounded-xl border border-amber-200 bg-amber-50 p-4">
              <p className="font-semibold text-amber-900">
                Research prototype
              </p>
              <p className="mt-1 text-sm leading-6 text-amber-800">
                AI-generated assessments may be incorrect or incomplete. Verify the original label and manufacturer information. Do not use this result as a food safety guarantee.
              </p>
            </div>

            <div className="space-y-5">
              {results.map((item) => (
                <ResultCard key={item.architecture} result={item} />
              ))}
            </div>

            {/* Original Image */}
            {image && (
              <div className="mt-6 rounded-xl border border-gray-200 bg-white p-5">
                <h3 className="font-semibold text-gray-900">
                  Original Food Label
                </h3>

                <p className="mt-1 text-sm text-gray-500">
                  Review the original image alongside the model evidence. OCR evidence highlighting is pending integration.
                </p>

                {/* eslint-disable-next-line @next/next/no-img-element -- Local uploaded blob preview. */}
                <img
                  src={image}
                  alt="Original food label"
                  className="mt-4 max-h-80 rounded-lg object-contain"
                />
              </div>
            )}

            <button
              onClick={handleReset}
              className="mt-6 w-full rounded-xl border border-gray-300 bg-white px-6 py-3 font-medium text-gray-700 transition hover:bg-gray-100"
            >
              Analyze Another Label
            </button>
          </section>
        )}

        {/* Footer */}
        <footer className="mt-16 border-t border-gray-200 pt-6 text-center">
          <p className="text-sm font-medium text-gray-700">
            LabelLens
          </p>
          <p className="mt-1 text-xs text-gray-400">
            Food Label Checker for Dietary Needs · Research Project
          </p>
        </footer>

      </div>
    </main>
  );
}
