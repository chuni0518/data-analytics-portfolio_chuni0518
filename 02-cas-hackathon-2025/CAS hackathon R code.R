# Import Data 
library(readxl)
sd=read_excel("C:\\Users\\user\\Documents\\CAS MASA\\SUMMARY_LATEST_20250920.xlsx")

# Basic cleanup for Start_Date and form Month & Year columns
library(dplyr)
library(lubridate)

sd <- sd %>%
  mutate(
    Start_Date = as.Date(Start_Date),        # convert to Date (drops UTC time part)
    Year = year(Start_Date),                 # extract Year as integer
    Month = month(Start_Date)                # extract Month as integer (1–12)
  )

colnames(sd) <- make.names(colnames(sd))


# Find the most influential Predictor Variables
# Load libraries
library(randomForest)
library(caret)

# Split data into training and testing
set.seed(123)
trainIndex <- createDataPartition(sd$No_of_Participant, p = 0.8, list = FALSE)
trainData <- sd[trainIndex, ]
testData  <- sd[-trainIndex, ]

# Fit Random Forest model
set.seed(123)
rf_model <- randomForest(No_of_Participant ~ ., data = trainData, importance = TRUE)

# Variable importance
# Get variable importance
importance_vals <- importance(rf_model)
importance_rank <- data.frame(
  Variable = rownames(importance_vals),
  IncMSE = importance_vals[, 1], 
  IncNodePurity = importance_vals[, 2]
) %>%
  arrange(desc(IncMSE))

# Show top 10 variables
top10 <- importance_rank %>% head(10)
print(top10)

# Optional: Plot only top 10
varImpPlot(rf_model, main = "Top 10 Important Variables", n.var = 10)

# Predict on test data
preds <- predict(rf_model, newdata = testData)

# Calculate metrics
rmse <- sqrt(mean((preds - testData$No_of_Participant)^2))  # Root Mean Squared Error
mae <- mean(abs(preds - testData$No_of_Participant))        # Mean Absolute Error
r2 <- cor(preds, testData$No_of_Participant)^2              # R-squared

cat("RMSE:", rmse, "\n")
cat("MAE:", mae, "\n")
cat("R2:", r2, "\n")

# Q1: How has attendance changed across events? (No_Participant, Start_Date)
# Visualization (time series + per-event bars)
library(ggplot2)

sd %>%
  group_by(Year) %>%
  summarise(Total_Participants = sum(No_of_Participant, na.rm = TRUE)) %>%
  ggplot(aes(x = Year, y = Total_Participants)) +
  geom_line(group = 1, linewidth = 1, color = "blue") +
  geom_point(size = 3, color = "red") +
  scale_x_continuous(breaks = 2014:2025) + 
  labs(
    title = "Trend of Participants Across Years",
    x = "Year of Event",
    y = "Total Number of Participants"
  ) +
  theme_minimal()

# Which quarter has highest number of participants
sd %>%
  group_by(Quarter) %>%
  summarise(Total_Participants = sum(No_of_Participant, na.rm = TRUE)) %>%
  arrange(desc(Total_Participants))

# Predictive modeling (ARIMA)
library(forecast)
library(tidyr)

# 1) Aggregate to monthly totals
monthly <- sd %>%
  mutate(YearMonth = floor_date(Start_Date, "month")) %>%
  group_by(YearMonth) %>%
  summarise(Total_Participants = sum(No_of_Participant, na.rm = TRUE), .groups = "drop") %>%
  arrange(YearMonth) %>%
  # fill missing months with 0
  complete(YearMonth = seq(min(YearMonth), max(YearMonth), by = "month"),
           fill = list(Total_Participants = 0))

# 2) Build time series
ts_data <- ts(monthly$Total_Participants,
              start = c(year(min(monthly$YearMonth)), month(min(monthly$YearMonth))),
              frequency = 12)

# 3) Fit ARIMA model
fit <- auto.arima(ts_data)

# 4) Forecast next 12 months
fc <- forecast(fit, h = 12)

# 5) Convert forecast to dataframe with real dates
fc_df <- data.frame(
  Date = seq(max(monthly$YearMonth) %m+% months(1),
             by = "month", length.out = 12),
  Forecast = as.numeric(fc$mean),
  Lo80 = fc$lower[,1], Hi80 = fc$upper[,1],
  Lo95 = fc$lower[,2], Hi95 = fc$upper[,2]
)

# 6) Plot with ggplot2 (cleaner than default forecast plot)
ggplot() +
  geom_line(data = monthly, aes(x = YearMonth, y = Total_Participants), color = "black") +
  geom_line(data = fc_df, aes(x = Date, y = Forecast), color = "blue") +
  geom_ribbon(data = fc_df, aes(x = Date, ymin = Lo95, ymax = Hi95), 
              alpha = 0.2, fill = "blue") +
  geom_ribbon(data = fc_df, aes(x = Date, ymin = Lo80, ymax = Hi80), 
              alpha = 0.3, fill = "blue") +
  labs(title = "Forecast of Monthly Participants (Next 12 Months)",
       x = "Date", y = "Number of Participants") +
  theme_minimal()

# Q2. What patterns emerge by event type, location, or audience?
# Event type → Event_Title, Delivery, Quarter
# Location → Location_State 
# Audience → ACAS, FCAS, Gender_Male, Gender_Female, Age_Joining_Event_*, Job_*, Current_Industry_*

summary_patterns <- sd %>%
  group_by(Year, Quarter, Location_State, Delivery) %>%
  summarise(
    ACAS = sum(ACAS, na.rm = TRUE),
    FCAS = sum(FCAS, na.rm = TRUE),
    Male = sum(Gender_Male, na.rm = TRUE),
    Female = sum(Gender_Female, na.rm = TRUE),
    Age_30 = sum(Age_Joining_Event_..30, na.rm = TRUE),
    Age_31_50 = sum(Age_Joining_Event_31.50, na.rm = TRUE),
    Age_51 = sum(Age_Joining_Event_..51, na.rm = TRUE),
    Total = ACAS + FCAS + Male + Female,
    .groups = "drop"
  )

head(summary_patterns)

# Delivery
summary_patterns %>%
  group_by(Year, Delivery) %>%
  summarise(Total = sum(Total, na.rm = TRUE), .groups = "drop") %>%
  ggplot(aes(x = factor(Year), y = Total, color = Delivery, group = Delivery)) +
  geom_line(size = 1.2) +
  geom_point() +
  labs(title = "Attendance Trends by Delivery Type",
       x = "Year", y = "Number of Participants") +
  theme_minimal()


# Gender
summary_patterns %>%
  group_by(Year) %>%
  summarise(Male = sum(Male, na.rm = TRUE),
            Female = sum(Female, na.rm = TRUE), .groups = "drop") %>%
  tidyr::pivot_longer(cols = c(Male, Female), names_to = "Gender", values_to = "Count") %>%
  ggplot(aes(x = factor(Year), y = Count, fill = Gender)) +
  geom_col(position = "dodge") +
  labs(title = "Gender Distribution by Year",
       x = "Year", y = "Participants") +
  theme_minimal()

# Location_State
# Step 1: Exclude "Unknown" and calculate total participants by location
top_locations <- summary_patterns %>%
  filter(Location_State != "Unknown") %>%
  group_by(Location_State) %>%
  summarise(Total = sum(Male, na.rm = TRUE) + sum(Female, na.rm = TRUE), .groups = "drop") %>%
  arrange(desc(Total)) %>%
  slice_head(n = 10) %>%
  pull(Location_State)

top10_states <- summary_patterns %>%
  filter(Location_State != "Unknown") %>%
  group_by(Location_State) %>%
  summarise(
    Total_Attendees = sum(Male, na.rm = TRUE) + sum(Female, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(desc(Total_Attendees)) %>%
  mutate(Rank = row_number()) %>%
  slice_head(n = 10)

top10_states

# Step 2: Filter dataset to only include top 10 locations
summary_patterns %>%
  filter(Location_State %in% top_locations) %>%
  group_by(Year, Location_State) %>%
  summarise(Total = sum(Male, na.rm = TRUE) + sum(Female, na.rm = TRUE), .groups = "drop") %>%
  ggplot(aes(x = factor(Year), y = Total, fill = Location_State)) +
  geom_col(position = "dodge") +
  labs(title = "Top 10 Locations Distribution by Year (Excluding Unknown)",
       x = "Year", y = "Participants", fill = "Location") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))



# ACAS, FCAS
summary_patterns %>%
  group_by(Year) %>%
  summarise(
    ACAS = sum(ACAS, na.rm = TRUE),
    FCAS = sum(FCAS, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_longer(cols = c(ACAS, FCAS), 
               names_to = "Type", values_to = "Count") %>%
  ggplot(aes(x = factor(Year), y = Count, color = Type, group = Type)) +
  geom_line(size = 1.2) +
  geom_point(size = 2) +
  labs(title = "ACAS vs FCAS Participation Trends by Year",
       x = "Year", y = "Number of Participants", color = "Participant Type") +
  theme_minimal()


# Age Pattern
summary_patterns %>%
  group_by(Year) %>%
  summarise(
    Age_30 = sum(Age_30, na.rm = TRUE),
    Age_31_50 = sum(Age_31_50, na.rm = TRUE),
    Age_51 = sum(Age_51, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  tidyr::pivot_longer(cols = starts_with("Age"),
                      names_to = "Age_Group", values_to = "Count") %>%
  ggplot(aes(x = Year, y = Count, fill = Age_Group)) +
  geom_col(position = "stack") +
  labs(title = "Age Group Trends Over Time",
       x = "Year", y = "Participants") +
  theme_minimal()

age_rank_table <- summary_patterns %>%
  group_by(Year) %>%
  summarise(
    Age_30 = sum(Age_30, na.rm = TRUE),
    Age_31_50 = sum(Age_31_50, na.rm = TRUE),
    Age_51 = sum(Age_51, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_longer(
    cols = c(Age_30, Age_31_50, Age_51),
    names_to = "Age_Group",
    values_to = "Attendees"
  ) %>%
  group_by(Year) %>%
  mutate(Rank = dense_rank(desc(Attendees))) %>%
  arrange(Year, Rank)

age_rank_table


# Q3: Can trends help forecast future attendance? 
# Load libraries
library(forecast)
library(dplyr)
library(lubridate)
library(ggplot2)

# --- Prepare yearly totals ---
yearly_totals <- sd %>%
  group_by(Year = year(Start_Date)) %>%
  summarise(total_participants = sum(No_of_Participant, na.rm = TRUE)) %>%
  arrange(Year)

print(yearly_totals)

# Turn into time series (yearly)
ts_yearly <- ts(yearly_totals$total_participants,
                start = min(yearly_totals$Year),
                frequency = 1)

# --- Rolling Forecast Function (yearly totals) ---
rolling_forecast_yearly <- function(ts_data, start_year, end_year, horizon = 1, model_type = "ARIMA") {
  train <- window(ts_data, start = start_year, end = end_year)
  
  # Fit models
  fit <- switch(model_type,
                "MA"   = Arima(train, order = c(0,0,1)),
                "ARMA" = Arima(train, order = c(1,0,1)),
                "ARIMA"= auto.arima(train))
  
  # Forecast horizon (1 year ahead)
  fcast <- forecast(fit, h = horizon)
  forecast_value <- as.numeric(fcast$mean)[1]
  
  forecast_year <- end_year + 1
  actual_value <- ifelse(forecast_year %in% yearly_totals$Year,
                         yearly_totals$total_participants[yearly_totals$Year == forecast_year],
                         NA)
  
  # Accuracy
  if (!is.na(actual_value)) {
    MAE  <- abs(forecast_value - actual_value)
    RMSE <- sqrt(mean((forecast_value - actual_value)^2))
    MAPE <- abs((forecast_value - actual_value) / actual_value) * 100
  } else {
    MAE <- RMSE <- MAPE <- NA
  }
  
  return(data.frame(
    model = model_type,
    train_period = paste(start_year, end_year, sep = "-"),
    forecast_year = forecast_year,
    forecast_total = forecast_value,
    actual_total = actual_value,
    MAE = MAE,
    RMSE = RMSE,
    MAPE = MAPE
  ))
}

# --- Define rolling windows (4 years each) ---
windows <- list(
  c(2014, 2017), c(2015, 2018), c(2016, 2019),
  c(2017, 2020), c(2018, 2021), c(2019, 2022),
  c(2020, 2023), c(2021, 2024)  # up to 2025
)

# --- Run forecasts for MA, ARMA, ARIMA ---
results <- do.call(rbind,
                   lapply(c("MA", "ARMA", "ARIMA"), function(m) {
                     do.call(rbind, lapply(windows, function(w) {
                       rolling_forecast_yearly(ts_yearly, w[1], w[2], horizon = 1, model_type = m)
                     }))
                   })
)

print(results)

# --- Summarize accuracy by model, excluding 2025 forecasts ---
model_performance_ex2025 <- results %>%
  filter(forecast_year != 2025) %>%
  group_by(model) %>%
  summarise(
    avg_MAE  = mean(MAE, na.rm = TRUE),
    avg_RMSE = mean(RMSE, na.rm = TRUE),
    avg_MAPE = mean(MAPE, na.rm = TRUE)
  ) %>%
  arrange(avg_MAPE)

print(model_performance_ex2025)

# Pick best model (lowest avg_MAPE)
best_model <- model_performance_ex2025 %>%
  slice_min(avg_MAPE) %>%
  pull(model)

cat("Best model is:", best_model, "\n")

# Extract rows for the best model
best_model_results <- results %>%
  filter(model == best_model)

print(best_model_results)

# ================================
# Forecast 2025–2027 using 4-year rolling windows
# ================================

# --- Forecast 2025 using 2021–2024 ---
train_2021_2024 <- window(ts_yearly, start = 2021, end = 2024)
fit_2025 <- auto.arima(train_2021_2024)
fcast_2025 <- forecast(fit_2025, h = 1)
val_2025 <- as.numeric(fcast_2025$mean)  # 4246

# --- Forecast 2026 using 2022–2025 (2025 is forecasted) ---
vals_2022_2025 <- c(
  yearly_totals$total_participants[yearly_totals$Year == 2022],
  yearly_totals$total_participants[yearly_totals$Year == 2023],
  yearly_totals$total_participants[yearly_totals$Year == 2024],
  val_2025
)
ts_2022_2025 <- ts(vals_2022_2025, start = 2022, frequency = 1)
fit_2026 <- auto.arima(ts_2022_2025)
fcast_2026 <- forecast(fit_2026, h = 1)
val_2026 <- as.numeric(fcast_2026$mean)

# --- Forecast 2027 using 2023–2026 (2025, 2026 are forecasts) ---
vals_2023_2026 <- c(
  yearly_totals$total_participants[yearly_totals$Year == 2023],
  yearly_totals$total_participants[yearly_totals$Year == 2024],
  val_2025,
  val_2026
)
ts_2023_2026 <- ts(vals_2023_2026, start = 2023, frequency = 1)
fit_2027 <- auto.arima(ts_2023_2026)
fcast_2027 <- forecast(fit_2027, h = 1)
val_2027 <- as.numeric(fcast_2027$mean)

# --- Final Forecasts 2025–2027 ---
future_forecasts <- data.frame(
  Year = 2025:2027,
  Forecast = c(val_2025, val_2026, val_2027)
)

print(future_forecasts)

# ================================
# Graph: Actual (2014–2025) vs Forecast (2018–2027)
# ================================
# Actuals
actuals <- yearly_totals %>%
  filter(Year >= 2014 & Year <= 2025) %>%
  mutate(type = "Actual", value = total_participants) %>%
  select(Year, value, type)

# Forecasts (2018–2027) = ARIMA results + extended 2026/2027
forecasts <- best_model_results %>%
  select(Year = forecast_year, value = forecast_total) %>%
  filter(Year >= 2018 & Year <= 2025) %>%
  bind_rows(future_forecasts %>% mutate(type = "Forecast", value = Forecast) %>% select(Year, value, type)) %>%
  mutate(type = "Forecast")

# Combine
combined <- bind_rows(actuals, forecasts)

# Plot
ggplot(combined, aes(x = Year, y = value, color = type)) +
  geom_line(size = 1) +
  geom_point(size = 2) +
  scale_color_manual(values = c("Actual" = "blue", "Forecast" = "red")) +
  scale_x_continuous(breaks = 2014:2027) +   # 👈 show all years
  labs(title = "Actual (2014–2025) vs Forecast (2018–2027)",
       x = "Year",
       y = "Total Participants",
       color = "Legend") +
  theme_minimal(base_size = 14) +
  theme(legend.position = "bottom")
