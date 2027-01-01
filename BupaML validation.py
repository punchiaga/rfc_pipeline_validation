# Databricks notebook source
# MAGIC %pip install bupaml==2.1.6.dev2

# COMMAND ----------

# MAGIC %pip install \
# MAGIC   bupaml==2.1.6.dev2 \
# MAGIC   numpy==1.24.4 \
# MAGIC   xgboost==2.1.4 \
# MAGIC   scikit-learn==1.3.0 \
# MAGIC   category_encoders==2.6.0 \
# MAGIC   optuna==4.5.0 \
# MAGIC   shap==0.49.1 \
# MAGIC   mlflow-skinny==3.18.0 \
# MAGIC   pydantic==2.14.4 \
# MAGIC   fairlearn==0.13.0 \
# MAGIC   cloudpickle==3.0.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from datetime import datetime, timedelta
from functools import reduce
from BupaML import BupaModel
from BupaML.ml.metrics import log_metrics
from BupaML.ml.utils import generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, to_timestamp

# COMMAND ----------

import inspect
from BupaML import BupaModel

print(inspect.getfile(BupaModel))

# COMMAND ----------

print(inspect.getsource(BupaModel.__init__))

# COMMAND ----------

print(BupaModel.__mro__)

# COMMAND ----------

import inspect

print(inspect.getfile(BupaModel.load_use_case_metadata))

# COMMAND ----------

print(inspect.getsource(BupaModel.load_use_case_metadata))


# COMMAND ----------

print(inspect.getsource(BupaModel.read_config_from_json))

# COMMAND ----------

print(inspect.getsource(BupaModel.load_model_metadata))

# COMMAND ----------

class BupaModel:
    def __init__(self, config_location: Optional[str] = None, model_name: Optional[str] = None, catalog: Optional[str] = None) -> None:
        # Default to a sane location for the location
        if config_location is None:
            self.config_location = "../../config"
        else:
            self.config_location = config_location
        # *** CALL load_use_case_metadata **********************
        self.load_use_case_metadata(self.config_location) # retrun _usecase_config an instant attrubute
        
        assert hasattr(self, "_usecase_config"), "A raw configuration dictionary has not been attached"
        # assert hasattr(self, "_model_config"), "A raw configuration dictionary has not been attached"
        
        
        # Expose all relevant fields.  
        self.use_case_name = self._usecase_config['use_case_name']
        self.cleaned_use_case_name = self.use_case_name.replace(" ","_").replace("-","_").lower()
        self.team = self._usecase_config['business_team']
        self.subteam = self._usecase_config['business_sub_team']
        self.bu = self._usecase_config['business_unit']
        self.model_output_schema = self._usecase_config['model_output_schema']
        self.data_schema = self._usecase_config['data_schema']

        # Read and workspace related fields if exists
         # Allow override of catalog if doesn't exist
        if catalog is not None:
            self.catalog = catalog
        else:
            try: # ****CALL  read_config_from_json ****
                self._workspace_config = self.read_config_from_json(os.path.join("/Workspace/ml","ml_workspace.json"))
                self.catalog = self._workspace_config['default_catalog']
                _logger.info("Workspace configuration loaded")
            except:
                _logger.error("No workspace configuration found")
                self._workspace_config = None
                raise AttributeError("Need either a workspace config with `default_catalog` or manually to provide via parameter")

        # Allow for loading use case only if specified
        if not model_name is None:
            self.model_name = model_name
            self.load_model_metadata(self.config_location, self.model_name)

            self.model_name = self._model_config['model_name']
            self.description = self._model_config['model_description']
            self.version = self._model_config['version']
            self.cleaned_model_name = self.model_name.replace("-","_").lower()
            self.cleaned_full_name = f"{self.cleaned_use_case_name}_{self.cleaned_model_name}"
            # Only set model_location if a catalog is available.  This is where the model should be stored in UC
            if hasattr(self, 'catalog'):
                self.model_location = f"{self.catalog}.{self.model_output_schema}.{self.cleaned_model_name}"
            else:
                _logger.warning("WARNING:  Model location not set because the catalog is not set.")
            self.model_extra_args = self._model_config['extra_args']
            _logger.info(f"Model name {self.model_name} loaded")
        else:
            _logger.warning("WARNING: Only use case configuration loaded so some fields will be None.  Supply model_name to load a specific model")
            self._model_config = None
            
        
        # Create a prefix to use on objects
        prefix_cols = [
            self.bu.lower(),
            self.team.lower().replace(" ","_")
        ]
        self.prefix_team =  "-".join(prefix_cols)
        if self.subteam != "":
            self.prefix_subteam = "-".join(prefix_cols + [self.subteam.lower().replace(" ","_")])
        else:
            self.prefix_subteam = None

        # Return some paths
        # NB: This is specific to non-UC workspaces and should be changed to derive from self.prefix_team or sub-team
        self.model_output_schema = self._usecase_config['model_output_schema']
        self.data_schema = self._usecase_config['data_schema']
        if 'deidentification_config' in self._usecase_config:
            try:
                self.deidentification_context = DeidentContext(**self._usecase_config['deidentification_config'])
            except:
                _logger.warning("Could not load deidentification config, appears is invalid")
        else:
            _logger.warning("No deidentification config found in use case config")


# COMMAND ----------

    def load_use_case_metadata(self, config_location: str) -> dict[str,str]:
        if not os.path.exists(config_location):
            raise IOError("Configuration location does not exist")

        _logger.info(f"Configuration base: {config_location}")

        self._usecase_config = self.read_config_from_json(os.path.join(config_location,"metadata.json"))
        return self._usecase_config


# COMMAND ----------

    def read_config_from_json(self, input_file: str) -> dict:
        try: 
            with open(input_file, 'r') as inf:
                conf = json.load(inf)
                return conf
            
        except Exception as ex:
            _logger.warning(f"Could not load file {input_file}")
            raise ex


# COMMAND ----------

    def load_model_metadata(self, config_location: str, model_name: str) -> dict[str,str]:
        if self.model_name not in self._usecase_config['models']:
            raise ValueError(f"Model name isn't in list of models.  Valid names are {self._usecase_config['models']}.")
        
        model_path = os.path.join(config_location,"models",model_name + ".json")
        if not os.path.exists(model_path):
            raise IOError("Model configuration file does not exist.")
        self._model_config = self.read_config_from_json(model_path)
        return self._model_config


# COMMAND ----------



# COMMAND ----------

# DBTITLE 1,How does BupaML's write_input_table()
import inspect
from BupaML.ml.utils import write_input_table

print(inspect.getsource(write_input_table))

# COMMAND ----------

# DBTITLE 1,write_input_table
def write_input_table(bupamodel: BupaModel,
                      df: DataFrame,
                      catalog: str,
                      input_table_name: str,
                      batch_process_id: str,
                      batch_process_dttm: str,
                      deidentified: bool = False,
                      add_encrypted_id: bool = False,
                      id_column: str | None = None,
                      is_scoring: bool = False,
                      _suppress_warning: bool = False
    ) -> str:
    """
    Writes model training table to Unity Catalog.
    
    .. deprecated:: 2.2.0
        Use write_trainingset_table() or write_scoring_input_table() instead.
        This function will be removed in a future version.

    Parameters:
        bupamodel         - BupaModel object
        df - Dataframe to be written to ADLS
        catalog          - Catalog name
        input_table_name - Name of the input table (table name only, rest is determined from catalog and BupaModel instance)
        batch_process_id - Batch process id
        batch_process_dttm - Batch process datetime (if not provided, current datetime is used)
        _suppress_warning - Internal parameter to suppress deprecation warning when called from wrapper functions
    """
    
    if not _suppress_warning:
        warnings.warn(
            "write_input_table() is deprecated and will be removed in a future version. "
            "Use write_trainingset_table() for training data or write_scoring_input_table() for scoring data.",
            DeprecationWarning,
            stacklevel=2
        )

    full_input_table_name = f"{catalog}.{bupamodel.data_schema}.{input_table_name}"
    inputDF = spark.table(full_input_table_name)

    batch_process_dttm_parsed = generate_batch_process_dttm(batch_process_dttm)
    assert isinstance(batch_process_dttm_parsed, str)

    _logger.info(f"Starting writing table name: {full_input_table_name}, batch_process_id: {batch_process_id}, batch_process_dttm: {batch_process_dttm_parsed}")

    # Check if table exists if not create
    training_table_exists = spark.catalog.tableExists(full_input_table_name)

    # Append batch_process_id and batch_process_dttm if not already in input dataframe
    df = add_batch_cols(df, batch_process_id, batch_process_dttm_parsed)

    # Logic check, if add_encrypted_id is True but deidentified is not makes no sense
    if add_encrypted_id is True and deidentified is False:
        raise AttributeError("add_encrypted_id is True but requires deidentified to also be True to be used")
    
    # If deidentified, replace the entity_id with a hash value
    if deidentified is True:
        if id_column is None:
            raise ValueError("id_column must be provided if deidentified is True")

        if not hasattr(bupamodel, "deidentification_context") or bupamodel.deidentification_context is None:
            raise AttributeError("BupaModel instance does not have deidentification_context set.  Cannot proceed with deidentification.")

        _logger.info("Deidentifying entity_id column")
        original_columns = [c for c in df.columns if c != id_column]
        final_columns = ["record_id"] + original_columns
        df = df.withColumn(
            "record_id",
            add_record_id(
                id_column,
                context=bupamodel.deidentification_context,
                is_scoring=is_scoring
            )
        )

        # Furter manipulation if we are also encrypting
        if add_encrypted_id is True:
            final_columns.append("enc_id")

            df = df.withColumn(
                "enc_id", 
                add_enc_id(
                    id_column,
                    context=bupamodel.deidentification_context
                )
            )
        
        _logger.debug(f"Columns in output will be {final_columns}")
        df = df.select(final_columns)   # keep original column order with record_id first and no entity_id column

    if not training_table_exists:
        _logger.info(f"Creating new table {full_input_table_name}")
        df.write.mode("overwrite").saveAsTable(full_input_table_name)
    else:
        _logger.info(f"Appending to existing table {full_input_table_name}")
        check_batch_id(inputDF, batch_process_id)
        df.write.mode("append").saveAsTable(full_input_table_name)

    return full_input_table_name


# COMMAND ----------

# DBTITLE 1,check_batch_id
import inspect
from BupaML.ml.utils import check_batch_id

print(inspect.getsource(check_batch_id))

# COMMAND ----------

def check_batch_id(inputDF: DataFrame, batch_process_id: str, id_col: str = "batch_process_id") -> bool:
    """
    Checks if a batch process ID is in existing DataFrame and raises an exception if it does.

    Returns true if the batch process ID is already in the table

    Parameters:
        - inputDF: DataFrame to check
        - batch_process_id: value to check for
        - id_col: column name to check against (default: "batch_process_id")
    """
    # Explicity cast here in case want to do further manipulation
    if not isinstance(batch_process_id, str):
        batch_process_id = str(batch_process_id)

    if id_col not in inputDF.columns:
        raise AttributeError(f"Column '{id_col}' not found in DataFrame.")

    rowcount_by_batch_id = inputDF\
        .where(f"{id_col} = '{batch_process_id}'")\
        .select(id_col).distinct().count()

    batch_id_exists = rowcount_by_batch_id == 1

    print(f"Batch ID exists: {batch_id_exists}, rowcount: {rowcount_by_batch_id} for batch ID {batch_process_id}")

    return batch_id_exists


# COMMAND ----------

import inspect
from BupaML.ml.utils import write_scores

print(inspect.getsource(write_scores))

# COMMAND ----------

# DBTITLE 1,write_scores
def write_scores(bupamodel: BupaModel,
                 df: DataFrame,
                 batch_process_id: str,
                 batch_process_dttm: str,
                 catalog: str,
                 id_column: str | list[str]
    ) -> str:
    """
    Writes model scores table and updates metadata in Unity Catalog.

    Parameters:
        bupamodel          - BupaModel object
        df                 - Dataframe to be written to ADLS
        catalog            - Catalog name
        batch_process_id   - Batch process id
        batch_process_dttm - Batch process datetime (if not provided, current datetime is used)
        id_column          - Name of the ID column, or list of column names for a composite primary key
                             (e.g., "entity_id", "record_id", or ["person_id", "plan_id"]).
                             Used as primary key(s) in the feature store table alongside effective_dttm.
    """

    _logger.info("Starting write_scores()")

    # Normalise id_column to a list for uniform handling (backwards compatible with str)
    id_columns = [id_column] if isinstance(id_column, str) else list(id_column)

    # Check that effective_dttm is in the source df as in mandatory
    if "effective_dttm" not in df.columns:
        raise ValueError("Expected column 'effective_dttm' not found in input DataFrame.")

    # timeseries_column to always be effective_dttm
    timeseries_column = "effective_dttm"

    # NB: if `df` already has the columns batch_process_id and batch_process_dttm, then params in this function will be ignored
    df = add_batch_cols(df, batch_process_id, batch_process_dttm)

    full_table_name = f"{catalog}.{bupamodel.model_output_schema}.{bupamodel.cleaned_model_name}_scores"
    _logger.info(f"Target Feature Store table: {full_table_name}")

    fe = FeatureEngineeringClient()
    table_exists = spark.catalog.tableExists(full_table_name)
    _logger.debug(f"Table exists: {table_exists}")

    _logger.debug(f"Columns before reordering: {df.columns}")
    cols = fix_col_order(df.columns, primary_keys=id_columns, timeseries_column=timeseries_column)
    df = df.select(cols)
    _logger.debug(f"Columns after reordering: {df.columns}")

    # Check the output columns match the model schema from model.json
    meta_columns = bupamodel.get_output_cols()
    _logger.debug(f"Expected output columns: {meta_columns}")
    _excluded_cols = set(id_columns + [timeseries_column, "batch_process_id", "batch_process_dttm", "model_version", "enc_id"])
    df_columns = [(cname, ctype) for cname, ctype in df.dtypes if cname not in _excluded_cols]
    _logger.debug(f"Dataframe columns: {df_columns}")
    if set(meta_columns) != set(df_columns):
        _logger.error("Datatype mismatch between model output columns and dataframe columns")
        raise QualityError(f"Datatype mismatch between model output columns and dataframe columns.  Expected {meta_columns}, got {df_columns}", full_table_name)

    # TODO: this requires which model alias, should be able to get from the dataframe (model_version column)
    # Check the types are the same in MLFlow model schema and the dataframe
    # model_schema = get_model_schema_from_uri(f"models:/{bupamodel.model_location}/{model_alias}", return_type="spark")

    if not table_exists:
        _logger.info(f"Creating new Feature Store table with columns {df.columns}")

        fe.create_table(
            name=full_table_name,
            primary_keys=id_columns + [timeseries_column],
            timestamp_keys=timeseries_column,
            df=df,
            description=f"Scores for model: {bupamodel.model_name} - includes predictions and metadata."
        )
        _logger.debug("Feature Store table created.")

        # Update UC Metadata
        update_table_metadata(full_table_name, bupamodel.description, bupamodel.get_meta_tags())

    else:
        _logger.info("Appending new data to Feature Store table.")

        existing_table = spark.table(full_table_name)
        if check_batch_id(existing_table, batch_process_id):
            raise QualityError("Batch process ID already exists, incremental updates to a batch are not supported", full_table_name)

        key_cols = id_columns + [timeseries_column]
        dup_count = check_pk_uniqueness(df, existing_table, key_cols)
        if dup_count > 0:
            raise QualityError(
                f"Found {dup_count} row(s) with ({', '.join(key_cols)}) combinations that already exist in the target table. "
                "This measure stops altering previous runs.",
                full_table_name
            )

        fe.write_table(
            name=full_table_name,
            df=df,
            mode="merge"
        )
        _logger.info("Data successfully appended.")

    _logger.info("write_scores() complete.\n")
    return full_table_name


# COMMAND ----------

# DBTITLE 1,add_batch_cols
import inspect
from BupaML.ml.utils import add_batch_cols

print(inspect.getsource(add_batch_cols))

# COMMAND ----------

def add_batch_cols(inputDF: DataFrame, batch_process_id: str, batch_process_dttm: str) -> DataFrame:
    """
    Adds batch process ID and/or Dttm.
    Behaviour is that if already exists in the table, then use that.  Both are checked independently.
    """
    existing_columns = inputDF.columns
    if "batch_process_id" not in existing_columns:
        inputDF = inputDF.withColumn("batch_process_id",lit(batch_process_id).cast(StringType()))
    else:
        _logger.warning("Batch process ID already exists in input dataframe, not adding again")
    if "batch_process_dttm" not in existing_columns:
        inputDF = inputDF.withColumn("batch_process_dttm",lit(batch_process_dttm).cast(TimestampType()))
    else:
        _logger.warning("Batch process DTTM already exists in input dataframe, not adding again")
    return inputDF


# COMMAND ----------

# DBTITLE 1,score_with_udf
import inspect
from BupaML.ml.score import score_with_udf

print(inspect.getsource(score_with_udf))

# COMMAND ----------

def score_with_udf(bupamodel: BupaModel,
                   df: DataFrame,    # Spark DataFrame
                   batch_process_id: str,
                   batch_process_dttm: str,
                   id_column: str,
                   model_alias: str | None = None, 
                   model_version: str | None = None,
                   result_type: pyspark.sql.types.DataType | str | None = None
                   ) -> DataFrame:
    """
    Score a Spark DataFrame using a UDF created from an MLflow model.
    
    You need to provide a model alias OR a model version, can't be both
    """

    # Make sure we haven't been provided both alias and version (and at least one)
    if (model_alias is not None) and (model_version is not None):
        raise ValueError("Provide either model_alias or model_version, not both.")

    resolved_alias = None
    resolved_version = None

    if (model_alias is None) and (model_version is None):
        _logger.info("No model alias or version provided; defaulting to alias 'champion'.")
        resolved_alias = "champion"
    elif model_alias is not None:
        if isinstance(model_alias, str) and model_alias.startswith("@"):
            raise ValueError("model_alias should not include '@' (pass 'champion', not '@champion').")
        resolved_alias = str(model_alias).strip()
    else:
        # explicit version path
        resolved_version = str(model_version).strip()
        if not resolved_version.isdigit():
            raise ValueError(f"Invalid model_version '{model_version}'; expected a numeric version string.")

    # Check that effective_dttm is in the source df as in mandatory
    if "effective_dttm" not in df.columns:
        raise ValueError("Expected column 'effective_dttm' not found in input DataFrame.")
    if id_column not in df.columns:
        raise ValueError(f"Expected ID column '{id_column}' not found in input DataFrame.")
    
    # timeseries_column to always be effective_dttm
    timeseries_column = "effective_dttm"


    _logger.debug("Starting score_with_udf()")

    uc_model_name = f"{bupamodel.catalog}.{bupamodel.model_output_schema}.{bupamodel.model_name}"

    client = MlflowClient()
    if resolved_alias is not None:
        # Resolve alias -> version
        try:
            mv = client.get_model_version_by_alias(uc_model_name, resolved_alias)
        except Exception as e:
            raise RuntimeError(f"Alias '{resolved_alias}' not found for model '{uc_model_name}': {e}")
        resolved_version = mv.version
        model_uri = f"models:/{uc_model_name}@{resolved_alias}"
        _logger.info(f"Using alias '{resolved_alias}' -> resolved version {resolved_version}")
    else:
        # Version path; validate existence for clearer failures
        try:
            mv = client.get_model_version(name=uc_model_name, version=resolved_version)
        except Exception as e:
            raise RuntimeError(f"Version '{resolved_version}' not available for model '{uc_model_name}': {e}")
        model_uri = f"models:/{uc_model_name}/{resolved_version}"
        _logger.info(f"Using explicit version {resolved_version} (current stage: {mv.current_stage})")

    _logger.info(f"Model URI: {model_uri}")

    _logger.debug("Creating Spark UDF with model...")
    predict_udf = mlflow.pyfunc.spark_udf(
        spark,
        model_uri=model_uri,
        result_type=result_type,
        env_manager="local",
    )
    _logger.debug("UDF loaded.")
    

    # Check for duplicate input rows BEFORE prediction
    key_cols = [id_column, timeseries_column]

    # Always allow through enc_id if present
    if "enc_id" in df.columns:
        key_cols.append("enc_id")
        _logger.debug("enc_id column found, adding to primary key columns")

    _logger.info(f"Checking for duplicates in input data on columns: {key_cols}")
    dup_input = df.groupBy(key_cols).count().where("count > 1")
    if dup_input.count() > 0:
        print("Found duplicates in input data")

    else:
        print("No duplicates found in input before prediction.")

    # print("Enforcing schema...")
    # TODO: check this with a spark DF
    #scoring_pdf = enforce_schema(scoring_pdf, model)

    _logger.info("Performing predictions...")
    predictions_df = df\
        .withColumn("prediction", predict_udf(struct(*df.columns)))

    # Check for duplicates AFTER prediction
    # print(f"Checking for duplicates in predictions on columns: {key_cols}")
    # dup_output = predictions.groupby(key_cols).size().reset_index(name="count")
    # dup_output = dup_output[dup_output["count"] > 1]
    # if not dup_output.empty:
    #     print(f"Found {len(dup_output)} duplicate key combinations after prediction:")
    #     print(dup_output.head(10).to_string(index=False))
    # else:
    #     print("No duplicates found after prediction.")

    # Select just the score columns, adding model version to the final output
    predictions_df = predictions_df.select(key_cols + ["prediction"])\
        .withColumn("model_version", lit(resolved_version))

    _logger.debug(f"Final prediction DataFrame columns: {list(predictions_df.columns)}")
    _logger.debug(f"Spark DataFrame schema: {predictions_df.printSchema()}")

    _logger.info("score_with_udf() completed.\n")
    return predictions_df


# COMMAND ----------



# COMMAND ----------

# DBTITLE 1,Additional


# COMMAND ----------



# COMMAND ----------



# COMMAND ----------

