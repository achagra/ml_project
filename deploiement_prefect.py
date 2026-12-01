from prefect import serve

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(
            name="ml-pipeline-train",
            tags=["training", "mlops"],
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["evaluation", "mlops"],
        ),
        code_flow.to_deployment(
            name="ml-pipeline-code",
            tags=["code", "mlops"],
        ),
         all_flow.to_deployment(
    name="ml-pipeline-all",
    cron="*/2 * * * *",          # toutes les 2 minutes (test)
    tags=["full-pipeline", "mlops"],
),
    )
