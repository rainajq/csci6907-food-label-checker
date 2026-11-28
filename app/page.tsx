
"use client";

import { useState } from "react";

type Approach = "A" | "B" | "C";
type Status = "Suitable" | "Not Suitable" | "Unclear";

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

const approaches = [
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

function ResultCard({ approach }: { approach: Approach }) {
  const details = approaches.find((item) => item.value === approach)!;

  return (
    <div className="rounded-xl border border-gray-200 bg-white p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-semibold text-gray-900">
          Approach {approach}: {details.name}
        </h3>
        <span className="rounded-full bg-amber-100 px-3 py-1 text-xs font-medium text-amber-800">
          Demo
        </span>
      </div>

      <p className="mt-3 text-sm text-gray-500">
        {details.description}
      </p>

      <div className="mt-5 rounded-lg bg-gray-50 p-4">
        <p className="text-xs font-medium uppercase tracking-wide text-gray-500">
          Result
        </p>
        <p className="mt-1 text-xl font-bold text-amber-700">
          Unclear
        </p>
      </div>

      <div className="mt-5">
        <h4 className="font-medium text-gray-900">
          Explanation
        </h4>
        <p className="mt-2 text-sm leading-6 text-gray-600">
          This is a demonstration result. The actual model
          has not analyzed this food label yet. Connect the
          backend to generate a real dietary assessment.
        </p>
      </div>

      <div className="mt-5">
        <h4 className="font-medium text-gray-900">
          Supporting Evidence
        </h4>
        <p className="mt-2 rounded-lg bg-gray-50 p-3 text-sm text-gray-500">
          Evidence extracted from the food label will appear here.
        </p>
      </div>
    </div>
  );
}

export default function Home() {
  const [image, setImage] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");
  const [requirement, setRequirement] = useState("");
  const [approach, setApproach] = useState("compare");
  const [showResults, setShowResults] = useState(false);
  const [error, setError] = useState("");

  function handleImageUpload(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {
      setError("Please upload a JPG, JPEG, or PNG image.");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Please upload an image smaller than 10 MB.");
      event.target.value = "";
      return;
    }

    if (image) {
      URL.revokeObjectURL(image);
    }

    setImage(URL.createObjectURL(file));
    setFileName(file.name);
    setShowResults(false);
    setError("");
  }

  function handleAnalyze() {
    if (!image || !requirement) return;
    setShowResults(true);
  }

  function handleReset() {
    if (image) {
      URL.revokeObjectURL(image);
    }

    setImage(null);
    setFileName("");
    setRequirement("");
    setApproach("compare");
    setShowResults(false);
    setError("");
  }

  const selectedRequirement = requirements.find(
    (item) => item.value === requirement
  );

  const selectedApproaches: Approach[] =
    approach === "compare"
      ? ["A", "B", "C"]
      : [approach as Approach];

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
            Know what's in your food.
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
              Upload a clear picture of the ingredients or nutrition label.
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
                    {fileName}
                  </p>
                </div>

                <button
                  onClick={handleReset}
                  className="shrink-0 text-sm font-medium text-red-600 hover:text-red-800"
                >
                  Remove
                </button>
              </div>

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

          {error && (
            <p className="mt-3 text-sm text-red-600">{error}</p>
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
            onChange={(event) => {
              setRequirement(event.target.value);
              setShowResults(false);
            }}
            className="w-full rounded-lg border border-gray-300 bg-white px-4 py-3 text-gray-800 outline-none focus:border-green-600 focus:ring-2 focus:ring-green-100"
          >
            <option value="">Choose a requirement</option>
            {requirements.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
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
            Select one method or compare all three.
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
                  setShowResults(false);
                }}
                className="mt-1 accent-green-700"
              />
              <div>
                <p className="font-semibold text-gray-900">
                  Compare all three approaches
                </p>
                <p className="mt-1 text-sm text-gray-500">
                  View A, B, and C side by side.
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
                  onChange={() => {
                    setApproach(item.value);
                    setShowResults(false);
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
          disabled={!image || !requirement}
          className="mt-8 w-full rounded-xl bg-green-800 px-6 py-4 font-semibold text-white shadow-sm transition hover:bg-green-900 disabled:cursor-not-allowed disabled:bg-gray-300"
        >
          Analyze Food Label →
        </button>

        {!image || !requirement ? (
          <p className="mt-3 text-center text-xs text-gray-400">
            Upload an image and select a dietary requirement to continue.
          </p>
        ) : null}

        {/* Results */}
        {showResults && (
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
                Demonstration mode
              </p>
              <p className="mt-1 text-sm leading-6 text-amber-800">
                These are placeholder results to demonstrate
                the interface. The actual OCR and AI models
                are not connected yet.
              </p>
            </div>

            <div className="space-y-5">
              {selectedApproaches.map((item) => (
                <ResultCard key={item} approach={item} />
              ))}
            </div>

            {/* Original Image */}
            {image && (
              <div className="mt-6 rounded-xl border border-gray-200 bg-white p-5">
                <h3 className="font-semibold text-gray-900">
                  Original Food Label
                </h3>

                <p className="mt-1 text-sm text-gray-500">
                  Evidence highlighting will be displayed here
                  once the OCR backend is connected.
                </p>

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
