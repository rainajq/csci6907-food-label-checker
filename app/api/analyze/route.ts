
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 300_000;

const SUPPORTED_REQUIREMENTS = new Set([
  "vegan",
  "vegetarian",
  "gluten_free",
]);

const SUPPORTED_APPROACHES = new Set(["A", "C"]);

function errorResponse(message: string, status: number) {
  return Response.json(
    { error: message },
    { status }
  );
}

export async function POST(request: Request) {
  // 1. Read incoming multipart form data.

  let formData: FormData;

  try {
    formData = await request.formData();
  } catch {
    return errorResponse(
      "Invalid multipart form data.",
      400
    );
  }

  const image = formData.get("image");
  const rawRequirement = formData.get("requirement");
  const rawApproach = formData.get("approach");

  // 2. Validate the uploaded food label.

  if (!image || typeof image === "string") {
    return errorResponse(
      "Please upload a food label image.",
      400
    );
  }

  if (image.size === 0) {
    return errorResponse(
      "The uploaded image is empty.",
      400
    );
  }

  if (image.size > MAX_IMAGE_BYTES) {
    return errorResponse(
      "Image must be at most 10 MB.",
      413
    );
  }

  if (
    image.type !== "image/jpeg" &&
    image.type !== "image/png"
  ) {
    return errorResponse(
      "Please upload a JPG or PNG image.",
      415
    );
  }

  // 3. Validate the selected dietary requirement.

  if (typeof rawRequirement !== "string") {
    return errorResponse(
      "A dietary requirement is required.",
      400
    );
  }

  let requirement = rawRequirement.trim().toLowerCase();

  if (requirement === "gluten") {
    requirement = "gluten_free";
  }

  if (!SUPPORTED_REQUIREMENTS.has(requirement)) {
    return errorResponse(
      "This dietary requirement is not supported by Approaches A and C.",
      400
    );
  }

  // 4. Validate the selected architecture.

  if (typeof rawApproach !== "string") {
    return errorResponse(
      "An architecture must be selected.",
      400
    );
  }

  const approach = rawApproach.trim().toUpperCase();

  // Reserved for teammate integration.
  if (approach === "B" || approach === "COMPARE") {
    return errorResponse(
      "This architecture is pending integration.",
      501
    );
  }

  if (!SUPPORTED_APPROACHES.has(approach)) {
    return errorResponse(
      "Unsupported architecture.",
      400
    );
  }

  // 5. Retrieve the private backend configuration.

  const backendUrl = process.env.LABELLENS_BACKEND_URL;

  if (!backendUrl) {
    return errorResponse(
      "The LabelLens backend URL has not been configured.",
      503
    );
  }

  const endpoint =
    `${backendUrl.replace(/\/+$/, "")}/analyze`;

  // 6. Construct the FastAPI request.

  const backendFormData = new FormData();

  backendFormData.append(
    "image",
    image,
    image.name
  );

  backendFormData.append(
    "requirement",
    requirement
  );

  backendFormData.append(
    "approach",
    approach
  );

  // 7. Forward the request to the Python backend.

  const controller = new AbortController();

  const timeout = setTimeout(
    () => controller.abort(),
    REQUEST_TIMEOUT_MS
  );

  try {
    const backendResponse = await fetch(endpoint, {
      method: "POST",
      body: backendFormData,
      signal: controller.signal,
      cache: "no-store",
      redirect: "error",
    });

    let result;

    try {
      result = await backendResponse.json();
    } catch {
      return errorResponse(
        "The backend returned an invalid response.",
        502
      );
    }

    // Preserve backend HTTP errors.

    if (!backendResponse.ok) {
      const message =
        typeof result?.detail === "string"
          ? result.detail
          : "Backend analysis failed.";

      return errorResponse(
        message,
        backendResponse.status
      );
    }

    // Preserve the actual model response, including
    // decisions, evidence and inference status.

    return Response.json(result, {
      status: backendResponse.status,
      headers: {
        "Cache-Control": "no-store",
      },
    });

  } catch (error) {
    if (controller.signal.aborted) {
      return errorResponse(
        "The analysis exceeded the request timeout.",
        504
      );
    }

    console.error("LabelLens backend request failed:", error);

    return errorResponse(
      "Unable to connect to the LabelLens backend.",
      503
    );

  } finally {
    clearTimeout(timeout);
  }
}
