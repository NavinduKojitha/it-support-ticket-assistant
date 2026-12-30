"""Emit the SageMaker Pipelines definition for one workshop release."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quality_gate import MINIMUM_MACRO_RECALL, METRIC_PATH


(
    bucket, dataset_uri, training_image, serving_image, job_role,
    package_group, version, training_type, evaluation_type, serving_type,
) = sys.argv[1:]

# "training" uses a SageMaker training job (the workshop default). "processing"
# runs the same training container as a SageMaker processing job instead. New
# accounts often have a training-job instance quota of 0 but a processing quota
# of 4 for ml.t3.medium, so "processing" works without a quota increase.
TRAINING_STEP = os.getenv("WORKSHOP_TRAINING_STEP", "training")
if TRAINING_STEP not in ("training", "processing"):
    raise SystemExit("WORKSHOP_TRAINING_STEP must be 'training' or 'processing'")

model_output_prefix = {
    "Std:Join": {
        "On": "/",
        "Values": [f"s3://{bucket}/training-output", {"Get": "Execution.PipelineExecutionId"}, "model"],
    }
}
if TRAINING_STEP == "training":
    model_uri = {"Get": "Steps.TrainModel.ModelArtifacts.S3ModelArtifacts"}
else:
    model_uri = {"Std:Join": {"On": "/", "Values": [*model_output_prefix["Std:Join"]["Values"], "model.tar.gz"]}}
report_prefix = {
    "Std:Join": {
        "On": "/",
        "Values": [f"s3://{bucket}/evaluation-output", {"Get": "Execution.PipelineExecutionId"}],
    }
}
report_uri = {
    "Std:Join": {
        "On": "/",
        "Values": [*report_prefix["Std:Join"]["Values"], "evaluation.json"],
    }
}

training = {
    "Name": "TrainModel",
    "Type": "Training",
    "Arguments": {
        "RoleArn": job_role,
        "AlgorithmSpecification": {"TrainingImage": training_image, "TrainingInputMode": "File"},
        "InputDataConfig": [{
            "ChannelName": split,
            "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix",
                "S3Uri": f"{dataset_uri.rstrip('/')}/{split}.csv",
                "S3DataDistributionType": "FullyReplicated",
            }},
        } for split in ("train", "validation")],
        "OutputDataConfig": {"S3OutputPath": f"s3://{bucket}/training-output"},
        "ResourceConfig": {"InstanceType": training_type, "InstanceCount": 1, "VolumeSizeInGB": 10},
        "StoppingCondition": {"MaxRuntimeInSeconds": 900},
        "Environment": {
            "WORKSHOP_MODEL_VERSION": version,
        },
        "EnableNetworkIsolation": True,
    },
}


def processing_input(name, uri):
    return {
        "InputName": name,
        "S3Input": {
            "S3Uri": uri,
            "LocalPath": f"/opt/ml/processing/{name}",
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }


if TRAINING_STEP == "processing":
    training = {
        "Name": "TrainModel",
        "Type": "Processing",
        "Arguments": {
            "RoleArn": job_role,
            "AppSpecification": {
                "ImageUri": training_image,
                "ContainerEntrypoint": ["python", "/opt/program/train.py"],
            },
            "Environment": {
                "WORKSHOP_MODEL_VERSION": version,
                "WORKSHOP_TRAIN_PATH": "/opt/ml/processing/train/train.csv",
                "WORKSHOP_VALIDATION_PATH": "/opt/ml/processing/validation/validation.csv",
                "WORKSHOP_MODEL_DIR": "/opt/ml/processing/model",
                "WORKSHOP_PACKAGE_MODEL": "1",
            },
            "ProcessingInputs": [
                processing_input(split, f"{dataset_uri.rstrip('/')}/{split}.csv") for split in ("train", "validation")
            ],
            "ProcessingResources": {
                "ClusterConfig": {"InstanceCount": 1, "InstanceType": training_type, "VolumeSizeInGB": 10}
            },
            "ProcessingOutputConfig": {"Outputs": [{
                "OutputName": "model",
                "S3Output": {
                    "S3Uri": model_output_prefix,
                    "LocalPath": "/opt/ml/processing/model",
                    "S3UploadMode": "EndOfJob",
                },
            }]},
            "NetworkConfig": {"EnableNetworkIsolation": True},
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
        },
    }


evaluation = {
    "Name": "EvaluateModel",
    "Type": "Processing",
    "PropertyFiles": [{
        "PropertyFileName": "EvaluationReport",
        "OutputName": "evaluation",
        "FilePath": "evaluation.json",
    }],
    "Arguments": {
        "RoleArn": job_role,
        "AppSpecification": {
            "ImageUri": training_image,
            "ContainerEntrypoint": ["python", "/opt/program/evaluate.py"],
            "ContainerArguments": [
                "--model", "/opt/ml/processing/model/model.tar.gz",
                "--data", "/opt/ml/processing/data/test.csv",
                "--report", "/opt/ml/processing/evaluation/evaluation.json",
            ],
        },
        "ProcessingInputs": [processing_input("model", model_uri), processing_input("data", f"{dataset_uri.rstrip('/')}/test.csv")],
        "ProcessingResources": {
            "ClusterConfig": {"InstanceCount": 1, "InstanceType": evaluation_type, "VolumeSizeInGB": 10}
        },
        "ProcessingOutputConfig": {"Outputs": [{
            "OutputName": "evaluation",
            "S3Output": {
                "S3Uri": report_prefix,
                "LocalPath": "/opt/ml/processing/evaluation",
                "S3UploadMode": "EndOfJob",
            },
        }]},
        "NetworkConfig": {"EnableNetworkIsolation": True},
        "StoppingCondition": {"MaxRuntimeInSeconds": 900},
    },
}
register = {
    "Name": "RegisterCandidate",
    "Type": "RegisterModel",
    "Arguments": {
        "ModelPackageGroupName": package_group,
        "ModelPackageDescription": f"IT support ticket pipeline release {version}",
        "ModelApprovalStatus": "PendingManualApproval",
        "SkipModelValidation": "All",
        "CustomerMetadataProperties": {"ReleaseVersion": version},
        "InferenceSpecification": {
            "Containers": [{"Image": serving_image, "ModelDataUrl": model_uri}],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
            "SupportedRealtimeInferenceInstanceTypes": [serving_type],
        },
        "ModelMetrics": {"ModelQuality": {
            "Statistics": {"ContentType": "application/json", "S3Uri": report_uri},
        }},
    },
}
gate = {
    "Name": "CheckMacroRecall",
    "Type": "Condition",
    "Arguments": {
        "Conditions": [{
            "Type": "GreaterThanOrEqualTo",
            "LeftValue": {"Std:JsonGet": {
                "PropertyFile": {"Get": "Steps.EvaluateModel.PropertyFiles.EvaluationReport"},
                "Path": METRIC_PATH,
            }},
            "RightValue": {"Get": "Parameters.MinimumMacroRecall"},
        }],
        "IfSteps": [register],
        "ElseSteps": [{
            "Name": "RejectBelowThreshold",
            "Type": "Fail",
            "Arguments": {"ErrorMessage": "Macro-average recall is below the configured quality gate; registration blocked."},
        }],
    },
}

print(json.dumps({
    "Version": "2020-12-01",
    "Parameters": [{
        "Name": "MinimumMacroRecall",
        "Type": "Float",
        "DefaultValue": MINIMUM_MACRO_RECALL,
        "Description": "Minimum held-out macro recall over account, hardware, network and software.",
    }],
    "Steps": [training, {**evaluation, "DependsOn": ["TrainModel"]} if TRAINING_STEP == "processing" else evaluation, gate],
}, indent=2))
