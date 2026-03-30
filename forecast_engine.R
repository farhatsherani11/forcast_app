library(prophet)
library(dplyr)

prophet_model <- NULL

fit_prophet_model <- function(ds, y, params = list()) {
  tryCatch({

    df <- data.frame(
      ds = as.Date(ds),
      y = as.numeric(y)
    )

    df <- df[complete.cases(df), ]
    df <- df %>% group_by(ds) %>% summarise(y = mean(y), .groups = "drop")

    if (nrow(df) < 2) stop("Insufficient data")

    prophet_model <<- prophet(
      df,
      seasonality.mode = params$seasonality_mode %||% "additive"
    )

    list(status="success", message = "Model fitted", n_observations = nrow(df))

  }, error = function(e) {
    list(status = "error", message = e$message, n_observations = 0)
  })
}

generate_forecast <- function(periods = 365, freq = "D") {
  tryCatch({

    future <- make_future_dataframe(prophet_model, periods = periods, freq = freq)
    fc <- predict(prophet_model, future)

    list(
      status = "success",
      forecast = list(
        ds = as.character(fc$ds),
        yhat = fc$yhat,
        yhat_lower = fc$yhat_lower,
        yhat_upper = fc$yhat_upper
      )
    )

  }, error = function(e) {
    list(status = "error", message = e$message)
  })
}

`%||%` <- function(a, b) if (!is.null(a)) a else b
