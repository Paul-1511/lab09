## ========================================================
## LABORATORIO 9 - REDES NEURONALES ARTIFICIALES (RNA)
## Actividades 1 al 8 - Versión CORREGIDA
## ========================================================

library(caret)
library(nnet)
library(ggplot2)

# ====================== ACTIVIDAD 1 ======================
load("listings.RData")

listings$price <- as.numeric(gsub("[$,]", "", listings$price))

if (!"precio_cat" %in% names(listings)) {
  q33 <- quantile(listings$price, 0.33, na.rm = TRUE)
  q66 <- quantile(listings$price, 0.66, na.rm = TRUE)
  
  listings$precio_cat <- cut(listings$price,
                             breaks = c(-Inf, q33, q66, Inf),
                             labels = c("económico", "medio", "caro"),
                             include.lowest = TRUE)
}

set.seed(123)
index <- createDataPartition(listings$precio_cat, p = 0.7, list = FALSE)
trainData <- listings[index, ]
testData  <- listings[-index, ]

# ====================== ACTIVIDAD 2 ======================
predictors <- c("room_type", "accommodates", "bedrooms", "bathrooms", 
                "review_scores_rating", "number_of_reviews", 
                "host_is_superhost", "instant_bookable",
                "neighbourhood_cleansed", "property_type")

vars_modelo <- c("precio_cat", predictors)

trainData <- trainData[complete.cases(trainData[, vars_modelo]), ]
testData  <- testData[complete.cases(testData[, vars_modelo]), ]

# === CORRECCIÓN CLAVE: Unificar niveles de factores ===
for (col in c("neighbourhood_cleansed", "property_type", "room_type")) {
  trainData[[col]] <- as.factor(trainData[[col]])
  testData[[col]]  <- as.factor(testData[[col]])
  
  # Unir niveles de train y test
  all_levels <- unique(c(levels(trainData[[col]]), levels(testData[[col]])))
  trainData[[col]] <- factor(trainData[[col]], levels = all_levels)
  testData[[col]]  <- factor(testData[[col]], levels = all_levels)
  
  # Convertir a make.names para evitar problemas con caret
  levels(trainData[[col]]) <- make.names(levels(trainData[[col]]))
  levels(testData[[col]])  <- make.names(levels(testData[[col]]))
}

# Reducir tamaño de entrenamiento
set.seed(123)
trainData <- trainData[sample(nrow(trainData), min(5000, nrow(trainData))), ]

cat("→ Datos preparados:", nrow(trainData), "filas en train\n")

# ====================== ACTIVIDAD 3 ======================
cat("\n=== ENTRENANDO MODELOS DE REDES NEURONALES ===\n")

# Modelo 1: Topología pequeña
set.seed(123)
cat("Entrenando RNA 1: 5 neuronas ocultas...\n")
start_time1 <- Sys.time()

rna1 <- train(precio_cat ~ .,
              data = trainData[, c("precio_cat", predictors)],
              method = "nnet",
              trControl = trainControl(method = "cv", number = 5),
              tuneGrid = data.frame(size = 5, decay = 0.1),
              trace = FALSE,
              MaxNWts = 15000)

time1 <- difftime(Sys.time(), start_time1, units = "secs")

# Modelo 2: Topología más compleja
set.seed(123)
cat("Entrenando RNA 2: 20 neuronas ocultas...\n")
start_time2 <- Sys.time()

rna2 <- train(precio_cat ~ .,
              data = trainData[, c("precio_cat", predictors)],
              method = "nnet",
              trControl = trainControl(method = "cv", number = 5),
              tuneGrid = data.frame(size = 20, decay = 0.05),
              trace = FALSE,
              MaxNWts = 25000)

time2 <- difftime(Sys.time(), start_time2, units = "secs")

cat("\nTiempo RNA1:", round(time1, 2), "segundos\n")
cat("Tiempo RNA2:", round(time2, 2), "segundos\n")

# ====================== ACTIVIDAD 4-5 ======================
cat("\nGenerando predicciones...\n")
pred_rna1 <- predict(rna1, testData)
pred_rna2 <- predict(rna2, testData)

# ====================== ACTIVIDAD 6 ======================
cat("\n=== MATRIZ DE CONFUSIÓN RNA 1 ===\n")
cm1 <- confusionMatrix(pred_rna1, testData$precio_cat)
print(cm1)

cat("\n=== MATRIZ DE CONFUSIÓN RNA 2 ===\n")
cm2 <- confusionMatrix(pred_rna2, testData$precio_cat)
print(cm2)

# ====================== ACTIVIDAD 6 (Comparación) ======================
cat("\n=== COMPARACIÓN ===\n")
cat("RNA1 -> Accuracy:", round(cm1$overall["Accuracy"], 4), 
    "| Kappa:", round(cm1$overall["Kappa"],4), "\n")
cat("RNA2 -> Accuracy:", round(cm2$overall["Accuracy"], 4), 
    "| Kappa:", round(cm2$overall["Kappa"],4), "\n")
cat("Tiempo RNA1:", round(time1,1), "s | Tiempo RNA2:", round(time2,1), "s\n")

# ====================== ACTIVIDAD 7 ======================
cat("\n=== ANÁLISIS DE SOBREAJUSTE ===\n")
train_pred1 <- predict(rna1, trainData)
train_pred2 <- predict(rna2, trainData)

cat("RNA1 -> Train Acc:", round(mean(train_pred1 == trainData$precio_cat),4),
    "| Test Acc:", round(cm1$overall["Accuracy"],4), "\n")
cat("RNA2 -> Train Acc:", round(mean(train_pred2 == trainData$precio_cat),4),
    "| Test Acc:", round(cm2$overall["Accuracy"],4), "\n")

# ====================== ACTIVIDAD 8 ======================
cat("\n=== TUNEO DEL MEJOR MODELO ===\n")

tune_grid <- expand.grid(size = c(10, 15, 20), 
                         decay = c(0.001, 0.01, 0.1))

set.seed(123)
rna_tuned <- train(precio_cat ~ .,
                   data = trainData[, c("precio_cat", predictors)],
                   method = "nnet",
                   trControl = trainControl(method = "cv", number = 5),
                   tuneGrid = tune_grid,
                   trace = FALSE,
                   MaxNWts = 30000)

cat("Mejores parámetros:\n")
print(rna_tuned$bestTune)

pred_tuned <- predict(rna_tuned, testData)
cm_tuned <- confusionMatrix(pred_tuned, testData$precio_cat)
print(cm_tuned)