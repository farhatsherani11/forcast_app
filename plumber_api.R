# plumber_api.R
library(plumber)
library(prophet)
library(forecast)
library(dplyr)
library(jsonlite)

# Global models
prophet_model <- NULL
arima_model <- NULL
ets_model <- NULL
training_data <- NULL
test_data <- NULL

#* Health check
#* @get /ping
function() {
  list(status = "ok")
}

#* Fit models (Prophet, ARIMA, ETS)
#* @post /fit
function(req) {
  
  body <- jsonlite::fromJSON(req$postBody)
  
  df <- data.frame(
    ds = as.Date(body$ds),
    y  = as.numeric(body$y)
  )
  
  df <- df[complete.cases(df), ]
  df <- df %>%
    group_by(ds) %>%
    summarise(y = mean(y), .groups = "drop")
  
  if (nrow(df) < 2) {
    return(list(status="error", message="Insufficient data"))
  }
  
  # Train/test split
  test_size <- body$test_size %||% 0.2
  split_idx <- floor(nrow(df) * (1 - test_size))
  
  training_data <<- df[1:split_idx, ]
  test_data <<- df[(split_idx + 1):nrow(df), ]
  
  params <- body$params
  model_type <- body$model_type %||% "prophet"
  
  tryCatch({
    
    if (model_type == "prophet") {
      prophet_model <<- prophet(
        training_data,
        seasonality.mode = params$seasonality_mode %||% "additive",
        yearly.seasonality = params$yearly_seasonality %||% "auto",
        weekly.seasonality = params$weekly_seasonality %||% "auto",
        daily.seasonality = params$daily_seasonality %||% "auto",
        changepoint.prior.scale = params$changepoint_prior_scale %||% 0.05,
        seasonality.prior.scale = params$seasonality_prior_scale %||% 10
      )
    } else if (model_type == "arima") {
      ts_data <- ts(training_data$y)
      arima_model <<- auto.arima(ts_data)
    } else if (model_type == "ets") {
      ts_data <- ts(training_data$y)
      ets_model <<- ets(ts_data)
    }
    
    list(
      status="success", 
      n_train=nrow(training_data),
      n_test=nrow(test_data),
      model_type=model_type
    )
    
  }, error = function(e) {
    list(status="error", message=e$message)
  })
}

#* Generate forecast
#* @post /forecast
function(req) {
  
  body <- jsonlite::fromJSON(req$postBody)
  periods <- body$periods
  model_type <- body$model_type %||% "prophet"
  
  tryCatch({
    
    if (model_type == "prophet") {
      if (is.null(prophet_model)) {
        return(list(status="error", message="Prophet model not fitted"))
      }
      future <- make_future_dataframe(prophet_model, periods = periods)
      fc <- predict(prophet_model, future)
      
      result <- list(
        ds = as.character(fc$ds),
        yhat = fc$yhat,
        yhat_lower = fc$yhat_lower,
        yhat_upper = fc$yhat_upper
      )
      
    } else if (model_type == "arima") {
      if (is.null(arima_model)) {
        return(list(status="error", message="ARIMA model not fitted"))
      }
      fc <- forecast(arima_model, h = periods)
      
      # Create future dates
      last_date <- training_data$ds[nrow(training_data)]
      future_dates <- seq(last_date + 1, by = "day", length.out = periods)
      
      result <- list(
        ds = as.character(c(training_data$ds, future_dates)),
        yhat = c(fitted(arima_model), as.numeric(fc$mean)),
        yhat_lower = c(fitted(arima_model), as.numeric(fc$lower[,2])),
        yhat_upper = c(fitted(arima_model), as.numeric(fc$upper[,2]))
      )
      
    } else if (model_type == "ets") {
      if (is.null(ets_model)) {
        return(list(status="error", message="ETS model not fitted"))
      }
      fc <- forecast(ets_model, h = periods)
      
      last_date <- training_data$ds[nrow(training_data)]
      future_dates <- seq(last_date + 1, by = "day", length.out = periods)
      
      result <- list(
        ds = as.character(c(training_data$ds, future_dates)),
        yhat = c(fitted(ets_model), as.numeric(fc$mean)),
        yhat_lower = c(fitted(ets_model), as.numeric(fc$lower[,2])),
        yhat_upper = c(fitted(ets_model), as.numeric(fc$upper[,2]))
      )
    }
    
    list(status="success", forecast=result)
    
  }, error = function(e) {
    list(status="error", message=e$message)
  })
}

#* Calculate metrics on test set
#* @post /metrics
function(req) {
  
  if (is.null(test_data) || nrow(test_data) == 0) {
    return(list(status="error", message="No test data available"))
  }
  
  body <- jsonlite::fromJSON(req$postBody)
  model_type <- body$model_type %||% "prophet"
  
  tryCatch({
    
    if (model_type == "prophet") {
      fc <- predict(prophet_model, test_data)
      predictions <- fc$yhat
    } else if (model_type == "arima") {
      fc <- forecast(arima_model, h = nrow(test_data))
      predictions <- as.numeric(fc$mean)
    } else if (model_type == "ets") {
      fc <- forecast(ets_model, h = nrow(test_data))
      predictions <- as.numeric(fc$mean)
    }
    
    actual <- test_data$y
    
    # Calculate metrics
    rmse <- sqrt(mean((actual - predictions)^2))
    mae <- mean(abs(actual - predictions))
    mape <- mean(abs((actual - predictions) / actual)) * 100
    
    list(
      status="success",
      metrics=list(
        rmse=rmse,
        mae=mae,
        mape=mape,
        model_type=model_type
      ),
      test_predictions=list(
        ds=as.character(test_data$ds),
        actual=actual,
        predicted=predictions
      )
    )
    
  }, error = function(e) {
    list(status="error", message=e$message)
  })
}

#* Compare all models
#* @post /compare
function(req) {
  
  if (is.null(test_data) || nrow(test_data) == 0) {
    return(list(status="error", message="No test data available"))
  }
  
  results <- list()
  
  # Prophet
  if (!is.null(prophet_model)) {
    fc_prophet <- predict(prophet_model, test_data)
    pred_prophet <- fc_prophet$yhat
    actual <- test_data$y
    
    results$prophet <- list(
      rmse = sqrt(mean((actual - pred_prophet)^2)),
      mae = mean(abs(actual - pred_prophet)),
      mape = mean(abs((actual - pred_prophet) / actual)) * 100
    )
  }
  
  # ARIMA
  if (!is.null(arima_model)) {
    fc_arima <- forecast(arima_model, h = nrow(test_data))
    pred_arima <- as.numeric(fc_arima$mean)
    
    results$arima <- list(
      rmse = sqrt(mean((actual - pred_arima)^2)),
      mae = mean(abs(actual - pred_arima)),
      mape = mean(abs((actual - pred_arima) / actual)) * 100
    )
  }
  
  # ETS
  if (!is.null(ets_model)) {
    fc_ets <- forecast(ets_model, h = nrow(test_data))
    pred_ets <- as.numeric(fc_ets$mean)
    
    results$ets <- list(
      rmse = sqrt(mean((actual - pred_ets)^2)),
      mae = mean(abs(actual - pred_ets)),
      mape = mean(abs((actual - pred_ets) / actual)) * 100
    )
  }
  
  # Find best model by RMSE
  rmse_values <- sapply(results, function(x) x$rmse)
  best_model <- names(which.min(rmse_values))
  
  list(
    status="success",
    comparison=results,
    best_model=best_model
  )
}

# Helper
`%||%` <- function(a, b) if (!is.null(a)) a else b