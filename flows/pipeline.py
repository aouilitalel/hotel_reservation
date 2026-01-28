"""Prefect orchestration for the MLOps pipeline."""

from __future__ import annotations

import argparse

from prefect import flow, task
from prefect.deployments import Deployment
from prefect.server.schemas.schedules import CronSchedule

from data_ingest import ingest_dataset
from monitor import run_drift_monitoring
from predict_batch import predict_batch
from preprocess import preprocess_dataset
from registry import promote_model
from train import train_models


@task
def ingest_task():
    return ingest_dataset()


@task
def preprocess_task(validated_path):
    return preprocess_dataset(validated_path)


@task
def train_task(register_model: bool = True):
    return train_models(register_model=register_model)


@task
def registry_task():
    return promote_model()


@task
def predict_task():
    return predict_batch()


@task
def monitor_task(raise_on_drift: bool = False):
    return run_drift_monitoring(raise_on_drift=raise_on_drift)


@flow(name="hotel-reservation-mlops")
def mlops_flow(run_inference: bool = True, run_monitor: bool = True):
    validated = ingest_task()
    preprocess_task(validated)
    train_task(register_model=True)
    registry_task()

    if run_inference:
        predict_task()

    if run_monitor:
        drift_detected, _ = monitor_task(raise_on_drift=False)
        if drift_detected:
            train_task(register_model=True)
            registry_task()


def build_deployment():
    deployment = Deployment.build_from_flow(
        flow=mlops_flow,
        name="daily",
        schedule=CronSchedule(cron="0 2 * * *", timezone="UTC"),
        work_queue_name="default",
    )
    deployment.apply()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true", help="Register the Prefect deployment")
    args = parser.parse_args()

    if args.deploy:
        build_deployment()
    else:
        mlops_flow()
