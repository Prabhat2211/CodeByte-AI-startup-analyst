from google.adk.agents import Agent, SequentialAgent
from google.adk.tools import google_search
from google.cloud import vision, storage
import json
import os
from typing import List

def run_ocr_and_extract(
    gcs_source_uri: str,
    gcs_output_uri: str,
    bucket_name: str,
    output_prefix: str) -> str:
    """
    Run OCR on a PDF/TIFF stored in GCS and return extracted text.

    Args:
        gcs_source_uri (str): Input file in GCS (e.g., gs://bucket/file.pdf).
        gcs_output_uri (str): Output prefix in GCS for Vision API results.
        bucket_name (str): GCS bucket name.
        output_prefix (str): Prefix where Vision API JSON will be written.

    Returns:
        str: Full extracted text from all pages.
    """

    # Vision API client
    client = vision.ImageAnnotatorClient()

    # Input config (PDF/TIFF)
    mime_type = "application/pdf" if gcs_source_uri.endswith(".pdf") else "image/tiff"
    feature = vision.Feature(type_=vision.Feature.Type.DOCUMENT_TEXT_DETECTION)

    gcs_source = vision.GcsSource(uri=gcs_source_uri)
    input_config = vision.InputConfig(gcs_source=gcs_source, mime_type=mime_type)

    gcs_destination = vision.GcsDestination(uri=gcs_output_uri)
    output_config = vision.OutputConfig(gcs_destination=gcs_destination, batch_size=2)

    async_request = vision.AsyncAnnotateFileRequest(
        features=[feature], input_config=input_config, output_config=output_config
    )

    # Run async OCR
    operation = client.async_batch_annotate_files(requests=[async_request])
    operation.result(timeout=420)

    # Download the output from GCS
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blobs = list(bucket.list_blobs(prefix=output_prefix))

    all_text = []
    for blob in blobs:
        if not blob.name.endswith(".json"):
            continue
        json_string = blob.download_as_text()
        response = json.loads(json_string)

        for resp in response["responses"]:
            if "fullTextAnnotation" in resp:
                all_text.append(resp["fullTextAnnotation"]["text"])

    return "\n".join(all_text)

from google.cloud import storage
import json

text_extraction_agent = Agent(
    model='gemini-2.5-flash',
    name='text_extraction_agent',
    description="Summarize the following pdf and save it in a folder in GCS",
    instruction=" You are an AI analyst. "
            "You can call OCR on a PDF in GCS using the provided tool, "
            "then summarize the deck into:\n"
            "a. Founders Profile\n"
            "b. Problem: Competition and Market Size\n"
            "c. Company Moat\n"
            "d. Team: Revenue, Team, Cost of Business, Founders Commitment, CAC",
    tools=[run_ocr_and_extract],
    output_key="summary"
)

research_enrichment_agent = Agent(
    model="gemini-2.5-flash",
    name="research_enrichment_agent",
    description="Take the summary and enrich it with market context, competition, and news.",
    instruction=(
        "You are a research analyst. Take the pitch deck summary and enrich each category "
        "by searching the web for relevant and recent information. "
        "Use the google_search tool to fact-check and add context to:\n"
        "a. Founders Profile\n"
        "b. Problem: Competition and Market Size\n"
        "c. Company Moat\n"
        "d. Team: Revenue, Team, Cost of Business, Founders Commitment, CAC\n"
        "Provide the final summary as output"
        "Also provide critical and important questions to ask during founders-investor meeting based on the summary"
    ),
    tools=[google_search],
    output_key="enriched_summary"
)

deck_analysis_pipeline = SequentialAgent(
    name="deck_analysis_pipeline",
    sub_agents=[text_extraction_agent, research_enrichment_agent],
    description="""Executes a sequence of extracting text and enriching summary.
    Provide only the final summary as output"""
)
root_agent = deck_analysis_pipeline