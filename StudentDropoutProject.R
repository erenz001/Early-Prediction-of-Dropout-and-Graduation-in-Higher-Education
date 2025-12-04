#===============================================================================
# Predicting Dropouts In Higher Education 
#===============================================================================
#load data
data <- read.csv2("ProjectEnrolmentData.csv", header = TRUE)

head(data)
summary(data)

library(dplyr)

df <- data %>% select(-Target)

# Remove mother and father qualification columns
df <- df %>% 
  select(-c(Mother.s.qualification, Father.s.qualification))

# Check the column names after removal
names(df)


# make GDP a numeric variable

data$GDP <- as.numeric(data$GDP)
data$Unemployment.rate <- as.numeric(data$Unemployment.rate)

data$Inflation.rate <- as.numeric(data$Inflation.rate)
data$Previous.qualification..grade. <- as.numeric(data$Previous.qualification..grade.)
data$Admission.grade <- as.numeric(data$Admission.grade)
data$Curricular.units.1st.sem..grade. <- as.numeric(data$Curricular.units.1st.sem..grade.)
data$Curricular.units.2nd.sem..grade. <- as.numeric(data$Curricular.units.2nd.sem..grade.)
data$Target <- as.factor(data$Target)
summary(data)

#===============================================================================
# PCA with all variables
#===============================================================================
library(tidyverse)
library(caret)
library(e1071)

# Old PCA Results
numeric_cols <- sapply(data, is.numeric)
X <- data[, numeric_cols]          # numeric features for PCA
#y <- data$Target
X_scaled <- scale(X)                # standardize features
pca_result <- prcomp(X_scaled, center = TRUE, scale. = TRUE)
summary(pca_result)

pc_data <- as.data.frame(pca_result$x[, 1:22])
pc_data$Target <- data$Target

library(caret)

train_data$Target <- as.factor(train_data$Target)
test_data$Target  <- as.factor(test_data$Target)

levels(train_data$Target)
table(train_data$Target)

numeric_cols <- sapply(data, is.numeric)
X <- data[, numeric_cols]
X$Target <- data$Target

set.seed(123)
trainIndex <- createDataPartition(X$Target, p = 0.7, list = FALSE)
train_data <- X[trainIndex, ]
test_data  <- X[-trainIndex, ]

library(nnet)

multi_model <- multinom(Target ~ ., data = train_data)
summary(multi_model)

model <- lm(Target ~ ., data = train_data)
summary(model)

summary(df)
head(df)

df$Target_binary <- as.factor(df$Target_binary)
levels(df$Target_binary)

names(df)

library(rpart)
# decision tree
tree_model <- rpart(Target ~ ., data = train_data, method = "class")
print(tree_model)
library(rpart.plot)

rpart.plot(tree_model)

# make new variable in Target in data which combines enrolled and graduated

data$Active <- data["Enrolled", "Graduated"]
summary(data)

data$Target_binary <- ifelse(data$Target %in% c("Graduate", "Enrolled"), "Non Dropout", "Dropout")
data$Target_binary <- as.factor(data$Target_binary)
summary(data$Target_binary)

#===============================================================================
#PCA without cirtain vaibles
#===============================================================================
# pca for df NEW AND USED
numeric_cols <- sapply(df, is.numeric)
X <- df[, numeric_cols]
X_scaled <- scale(X)
pca_result <- prcomp(X_scaled, center = TRUE, scale. = TRUE)
summary(pca_result)
pc_data <- as.data.frame(pca_result$x[, 1:22])
pc_data$Target_binary <- data$Target_binary
set.seed(123)

pca_result$rotation[,1:15]

top_pcs <- pca_result$rotation[,1:15]
imporant_matrix <- abs(top_pcs) >= 0.25
important_count <- rowSums(imporant_matrix)
important_vars <- names(important_count[important_count >= 3])
important_vars


train_index <- sample(1:nrow(pc_data), 0.7 * nrow(pc_data))
train_data <- pc_data[train_index, ]
test_data <- pc_data[-train_index, ]

colnames(train_data)

set.seed(123)
train_index <- sample(1:nrow(df), 0.7 * nrow(df))
train_data <- df[train_index, ]
test_data  <- df[-train_index, ]

#-------------------------------------------------------------------------------
# Numeric columns
numeric_cols <- c(
  "Previous.qualification..grade.", "Admission.grade",
  "Curricular.units.1st.sem..grade.", "Curricular.units.2nd.sem..grade.",
  "Unemployment.rate", "Inflation.rate", "GDP"
)

data[numeric_cols] <- lapply(data[numeric_cols], as.numeric)

# Target variable: Dropout vs Non-Dropout
data$Target_binary <- ifelse(data$Target %in% c("Graduate", "Enrolled"), "Non Dropout", "Dropout")
data$Target_binary <- as.factor(data$Target_binary)

# Check the conversion
str(data)
table(data$Target_binary)

#===============================================================================
# Get rid the OG target to clean 
#===============================================================================
df <- data %>% select(-c(Target))  # adjust if you have ID column

library(caret)
set.seed(123)

train_index <- createDataPartition(df$Target_binary, p = 0.7, list = FALSE)
train_data <- df[train_index, ]
test_data  <- df[-train_index, ]

#===============================================================================
# Build Decision Tree 
#===============================================================================
library(rpart)
library(rpart.plot)

# Fit decision tree
tree_model <- rpart(Target_binary ~ ., data = train_data, method = "class")

# Plot the tree
rpart.plot(tree_model, extra = 106)  # shows probabilities & percent of obs


# Predictions
pred <- predict(tree_model, newdata = test_data, type = "class")

# Evaluate performance
confusionMatrix(pred, test_data$Target_binary)

# Which features are most important
tree_model$variable.importance


# Check complexity parameter
printcp(tree_model)

# Prune using optimal cp
pruned_tree <- prune(tree_model, cp = tree_model$cptable[which.min(tree_model$cptable[,"xerror"]), "CP"])
rpart.plot(pruned_tree, extra = 106)

#END TREE 1---------------------------------------------------------------------
library(rpart.plot)

# Show splits in the boxes
rpart.plot(tree_model, 
           type = 2,      # type=2: all text inside boxes
           extra = 104,   # extra=104: shows class & probabilities
           fallen.leaves = TRUE, 
           box.palette = "RdYlGn")  # color by class


rpart.plot(tree_model, 
           type = 3,      # type=3: split labels all inside box
           extra = 101,   # predicted class + n (%)
           fallen.leaves = TRUE,
           cex = 0.8,    # font size
           box.palette = "Blues")  # blue gradient

# Load caret package (if not already loaded)
library(caret)

# Assuming 'pred' has your predicted classes and 'test_data$Target_binary' has actual classes
conf_matrix <- confusionMatrix(pred, test_data$Target_binary)

# Print the confusion matrix
print(conf_matrix)

# View variable importance
tree_model$variable.importance

# Sort variables by importance
sort(tree_model$variable.importance, decreasing = TRUE)

# Top 5 predictors
top5 <- head(sort(tree_model$variable.importance, decreasing = TRUE), 5)

# Print top 5
print(top5)

# Top 5 predictors
top5 <- head(sort(tree_model$variable.importance, decreasing = TRUE), 5)

# Combine names and values for labels
labels <- paste(names(top5), ":", round(top5, 2))

# Horizontal bar plot
bp <- barplot(top5,
              main = "Top 5 Predictors in Decision Tree",
              horiz = TRUE,            # horizontal bars
              col = "steelblue",
              las = 1,                 # horizontal labels
              xlim = c(0, max(top5)*1.2))  # space for text

# Add labels inside the bars
text(x = top5/2,                 # position text in middle of bar
     y = bp, 
     labels = labels, 
     cex = 0.8, 
     col = "white")

#===============================================================================
#RANDOM FOREST 1
#===============================================================================
library(randomForest)

# Train Random Forest model
set.seed(123)
rf_model <- randomForest(
  Target_binary ~ ., 
  data = train_data,
  ntree = 500,        # number of trees
  mtry = 3,           # number of features tried at each split
  importance = TRUE   # show variable importance
)

# View summary of model performance on training data
print(rf_model)

# Predict on test set
rf_pred <- predict(rf_model, newdata = test_data)

# Evaluate with confusion matrix
library(caret)
conf_matrix_rf <- confusionMatrix(rf_pred, test_data$Target_binary)
print(conf_matrix_rf)

# Variable importance
importance(rf_model)
varImpPlot(rf_model)


# ==============================================================================
#  ROC & AUC for Decision Tree and Random Forest
# ==============================================================================

library(pROC)

### --- DECISION TREE ROC/AUC ---
# Get class probabilities (second column = probability of "Dropout")
tree_prob <- predict(tree_model, newdata = test_data, type = "prob")[, "Dropout"]

# Create ROC curve
roc_tree <- roc(test_data$Target_binary, tree_prob, levels = c("Non Dropout", "Dropout"))

# Plot ROC
plot(roc_tree, col = "blue", lwd = 3, main = "ROC Curve - Decision Tree")

# AUC
auc_tree <- auc(roc_tree)
auc_tree


### --- RANDOM FOREST ROC/AUC ---
# Get probability the model assigns to "Dropout"
rf_prob <- predict(rf_model, newdata = test_data, type = "prob")[, "Dropout"]

# Create ROC curve
roc_rf <- roc(test_data$Target_binary, rf_prob, levels = c("Non Dropout", "Dropout"))

# Plot ROC
plot(roc_rf, col = "red", lwd = 3, main = "ROC Curve - Random Forest")

# AUC
auc_rf <- auc(roc_rf)
auc_rf


#===============================================================================
# --- ROC CURVES FOR TREE, RANDOM FOREST, AND BOOSTING ---
#===============================================================================
# Plot the first ROC curve (Decision Tree)
plot(roc_tree, 
     col = "blue", 
     lwd = 3, 
     main = "ROC: Tree vs Random Forest vs AdaBoost")

# Add Random Forest ROC
plot(roc_rf, 
     col = "red", 
     lwd = 3, 
     add = TRUE)

# Add AdaBoost ROC in GREEN
plot(roc_boost, 
     col = "green", 
     lwd = 3, 
     add = TRUE)

# Legend
legend("bottomright",
       legend = c("Decision Tree", "Random Forest", "AdaBoost (Boosted Tree)"),
       col = c("blue", "red", "green"),
       lwd = 3)


# ==============================================================================
# BOOSTING MODEL (AdaBoost) for Target_binary
# ==============================================================================
library(adabag)
library(rpart)
library(caret)
library(pROC)

# Fit AdaBoost model using decision stumps (maxdepth = 1)
boost_model <- boosting(
  Target_binary ~ ., 
  data = train_data,
  mfinal = 50,
  control = rpart.control(maxdepth = 1)
)


# Model summary
summary(boost_model)

# Predict on test data
boost_pred <- predict(boost_model, test_data)

# Confusion matrix (caret-style)
confusionMatrix(
  factor(boost_pred$class, levels = levels(test_data$Target_binary)),
  test_data$Target_binary
)

# Extract probability of the positive class (Dropout)
boost_prob <- boost_pred$prob[, 1]


# Variable importance from AdaBoost
boost_importance <- boost_model$importance

# Sort variables by importance (descending)
boost_importance_sorted <- sort(boost_importance, decreasing = TRUE)

# Print top 10 most important variables
top10_vars <- head(boost_importance_sorted, 10)
print(top10_vars)

# ROC + AUC
roc_boost <- roc(test_data$Target_binary, boost_prob)
plot(roc_boost, main = "ROC Curve - AdaBoost Model")
auc_boost <- auc(roc_boost)
auc_boost

#===================================================
#Changing the sensitivity and specificity ---------------------------------------------------
#================================================
library(dplyr)
library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)

#---------------------------------------------------
# Train/Test Split
#---------------------------------------------------
df <- data %>% select(-c(Target))  # remove ID columns if needed
set.seed(123)
train_index <- createDataPartition(df$Target_binary, p = 0.7, list = FALSE)
train_data <- df[train_index, ]
test_data  <- df[-train_index, ]

#---------------------------------------------------
# Fit a MORE AGGRESSIVE Decision Tree
#---------------------------------------------------
# Tune control parameters to increase sensitivity (smaller cp, smaller minsplit)
tree_model <- rpart(
  Target_binary ~ ., 
  data = train_data, 
  method = "class",
  control = rpart.control(cp = 0.01, minsplit = 10, maxdepth = 10)
)

# Plot tree
rpart.plot(tree_model, extra = 106)

#---------------------------------------------------
# Fit Random Forest
#---------------------------------------------------
rf_model <- randomForest(
  Target_binary ~ ., 
  data = train_data,
  ntree = 500,
  mtry = 3,
  importance = TRUE
)

#---------------------------------------------------
# Predict PROBABILITIES (not classes)
#---------------------------------------------------
tree_prob <- predict(tree_model, newdata = test_data, type = "prob")[, "Dropout"]
rf_prob   <- predict(rf_model,   newdata = test_data, type = "prob")[, "Dropout"]

#---------------------------------------------------
# Function to apply threshold + evaluate
#---------------------------------------------------
evaluate_threshold <- function(prob, threshold) {
  # assign class based on threshold
  pred <- ifelse(prob > threshold, "Dropout", "Non Dropout")
  # ensure factor levels match test data
  pred <- factor(pred, levels = levels(test_data$Target_binary))
  
  # compute confusion matrix with Dropout as positive
  confusionMatrix(pred, test_data$Target_binary, positive = "Dropout")
}

#---------------------------------------------------
#Test multiple thresholds to increase sensitivity
#---------------------------------------------------
thresholds <- c(0.50, 0.40, 0.35, 0.30, 0.25)
cat("=== Decision Tree Threshold Results ===\n")
for (t in thresholds) {
  cat("\nThreshold:", t, "\n")
  print(evaluate_threshold(tree_prob, t))
}

cat("\n=== Random Forest Threshold Results ===\n")
for (t in thresholds) {
  cat("\nThreshold:", t, "\n")
  print(evaluate_threshold(rf_prob, t))
}


#---------------------------------------------------
# View variable importance for RF
#---------------------------------------------------
varImpPlot(rf_model)

#===============================================================================
#EDA
#===============================================================================
eda <- read.csv2("ProjectEnrolmentData.csv")
# Correct way to read a semicolon-separated CSV
eda <- read.csv("ProjectEnrolmentData.csv", sep = ";", header = TRUE, stringsAsFactors = FALSE)

#===============================================================================
# Clustered Bar chart  "Student Outcome by Scholarship Holder"
#===============================================================================
ggplot(eda, aes(x = as.factor(Scholarship.holder), fill = Target)) +
  geom_bar(position = "dodge") +
  labs(
    title = "Student Outcome by Scholarship Holder",
    x = "Scholarship Holder",
    y = "Count of Students",
    fill = "Outcome"
  ) +
  scale_x_discrete(labels = c("0" = "No", "1" = "Yes")) +
  theme_minimal()

#===============================================================================
# Scatter Plot "Admission Grade vs. 1st Semester Grade by Student Outcomes"
#===============================================================================
library(dplyr)
eda_filtered <- eda %>% filter(Admission.grade > 0)

ggplot(eda_filtered, aes(x = Admission.grade,
                         y = Curricular.units.1st.sem..grade.,
                         color = Target)) +
  geom_point(alpha = 0.6, size = 2) +
  coord_cartesian(ylim = c(8, 20)) +
  scale_y_continuous(breaks = seq(5, 20, 1)) +
  labs(title = "Admission Grade vs. 1st Semester Grade by Student Outcome",
       x = "Admission Grade (0–200)",
       y = "1st Semester Average Grade (1–20)") +
  theme_minimal()

#===============================================================================
# Stacked 100% Bar charts "Dropout Rate by Gender" 
#===============================================================================
ggplot(eda, aes(x = as.factor(Gender), fill = Target)) +
  geom_bar(position = "fill") +
  scale_x_discrete(labels = c("0" = "Female", "1" = "Male")) +
  labs(title = "Dropout Rate by Gender",
       x = "Gender",
       y = "Proportion of Students",
       fill = "Status") +
  theme_minimal()

#===============================================================================
# Box Plots "Age at ENrollment by Dropout Status"
#===============================================================================
ggplot(eda, aes(x = Target, y = Age.at.enrollment, fill = Target)) +
  geom_boxplot() +
  labs(title = "Age at Enrollment by Dropout Status",
       x = "Dropout Status",
       y = "Age at Enrollment") +
  theme_minimal()

#===============================================================================
# Density Plot "Density Plot of Age at ENrollment by Dropout Status
#===============================================================================
library(dplyr)

eda %>%
  group_by(Target) %>%
  summarise(
    mean_age = mean(Age.at.enrollment, na.rm = TRUE),
    median_age = median(Age.at.enrollment, na.rm = TRUE),
    sd_age = sd(Age.at.enrollment, na.rm = TRUE),
    min_age = min(Age.at.enrollment, na.rm = TRUE),
    max_age = max(Age.at.enrollment, na.rm = TRUE)
  )


ggplot(eda, aes(x = Age.at.enrollment, fill = Target)) +
  geom_density(alpha = 0.5) +
  labs(title = "Density Plot of Age at Enrollment by Dropout Status",
       x = "Age at Enrollment",
       y = "Density") +
  theme_minimal()

#===============================================================================
# 100% Stacked Bar "Dropout by Debt Status"
#===============================================================================
ggplot(eda, aes(x = as.factor(Debtor), fill = Target)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_x_discrete(labels = c("0" = "No Debt", "1" = "Debt")) +
  labs(title = "Dropout by Debt Status",
       x = "Debt Status", y = "Percentage") +
  theme_minimal()

#drop out vs non drop out visual ------------------------------------------------------
# Plot 100% stacked bar
ggplot(student_status, aes(x="", y=Count, fill=Status)) +  # x="" for single stacked bar
  geom_bar(stat="identity", position="fill") +
  scale_y_continuous(labels = scales::percent_format()) +  # show y-axis as %
  geom_text(aes(label = paste0(round(Count/sum(Count)*100,1), "%")), 
            position = position_fill(vjust = 0.5)) +  # add % labels inside bar
  labs(title="Student Enrollment vs Dropout (Percentage)",
       y="Percentage of Students",
       x="") +
  theme_minimal() +
  theme(axis.ticks.x=element_blank(), axis.text.x=element_blank())  # hide x-axis text



ggplot(df, aes(x = Target_binary, y = Unpaid.Dues, fill = Target_binary)) +
  geom_boxplot() +
  labs(title = "Distribution of Unpaid Dues by Dropout Status",
       x = "Student Status",
       y = "Amount of Unpaid Dues") +
  theme_minimal() +
  scale_fill_manual(values = c("Non Dropout" = "steelblue", "Dropout" = "tomato"))
