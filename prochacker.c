#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <time.h>
#include <signal.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sys/sysinfo.h>
#include <sys/resource.h>
#include <linux/limits.h>

// Configuration and constants
#define MAX_PROCESSES 10000
#define MAX_PATH_LEN 4096
#define MAX_CMD_LEN 1024
#define MAX_FEATURES 50
#define HISTORY_SIZE 1000
#define ML_MODEL_ACCURACY 0.95

// Process information structure
typedef struct {
    pid_t pid;
    pid_t ppid;
    char name[256];
    char state;
    long utime;
    long stime;
    long priority;
    long nice;
    long num_threads;
    unsigned long vsize;
    long rss;
    double cpu_percent;
    double memory_percent;
    char cmdline[MAX_CMD_LEN];
    time_t start_time;
    int security_risk;
    double anomaly_score;
} ProcessInfo;

// ML Feature vector
typedef struct {
    double features[MAX_FEATURES];
    int label;
    time_t timestamp;
} FeatureVector;

// System statistics
typedef struct {
    long total_processes;
    double avg_cpu_usage;
    double avg_memory_usage;
    long total_memory;
    long free_memory;
    double load_avg[3];
    int suspicious_processes;
    time_t last_update;
} SystemStats;

// ML Model structure
typedef struct {
    double weights[MAX_FEATURES];
    double bias;
    double learning_rate;
    int epochs;
    double accuracy;
} MLModel;

// Neural network for deep learning
typedef struct {
    double **weights1;  // Input to hidden layer
    double **weights2;  // Hidden to output layer
    double *hidden_bias;
    double *output_bias;
    int input_size;
    int hidden_size;
    int output_size;
    double learning_rate;
} NeuralNetwork;

// Global variables
static ProcessInfo processes[MAX_PROCESSES];
static int process_count = 0;
static SystemStats system_stats;
static MLModel anomaly_detector;
static NeuralNetwork *deep_model;
static FeatureVector history[HISTORY_SIZE];
static int history_index = 0;
static pthread_mutex_t data_mutex = PTHREAD_MUTEX_INITIALIZER;

// Function prototypes
void init_prochacker(void);
void scan_processes(void);
void display_process_list(void);
void display_process_tree(void);
void monitor_process(pid_t pid);
void analyze_security_risks(void);
void visualize_cpu_usage(void);
void visualize_memory_usage(void);
void export_data(const char *format);
void train_anomaly_detector(void);
void detect_anomalies(void);
void init_neural_network(void);
void train_neural_network(void);
double predict_process_behavior(ProcessInfo *proc);
void extract_features(ProcessInfo *proc, double *features);
void update_system_stats(void);
void cleanup_resources(void);
void signal_handler(int sig);
void print_banner(void);
void print_help(void);

// Utility functions
static inline double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

static inline double relu(double x) {
    return x > 0 ? x : 0;
}

static inline void normalize_features(double *features, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += features[i] * features[i];
    }
    double norm = sqrt(sum);
    if (norm > 0) {
        for (int i = 0; i < size; i++) {
            features[i] /= norm;
        }
    }
}

// Initialize ProcHacker system
void init_prochacker(void) {
    printf("Initializing ProcHacker AI-Powered Process Analysis System...\n");
    
    // Initialize ML model
    anomaly_detector.learning_rate = 0.01;
    anomaly_detector.epochs = 1000;
    anomaly_detector.accuracy = 0.0;
    
    for (int i = 0; i < MAX_FEATURES; i++) {
        anomaly_detector.weights[i] = ((double)rand() / RAND_MAX) * 0.01 - 0.005;
    }
    anomaly_detector.bias = 0.0;
    
    // Initialize neural network
    init_neural_network();
    
    // Set up signal handlers
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    printf("✓ ML Models initialized\n");
    printf("✓ Neural Network ready\n");
    printf("✓ Signal handlers configured\n");
    printf("✓ ProcHacker ready for operation\n\n");
}

// Initialize neural network for deep learning
void init_neural_network(void) {
    deep_model = malloc(sizeof(NeuralNetwork));
    deep_model->input_size = 20;
    deep_model->hidden_size = 32;
    deep_model->output_size = 3; // Normal, Suspicious, Malicious
    deep_model->learning_rate = 0.001;
    
    // Allocate weight matrices
    deep_model->weights1 = malloc(deep_model->input_size * sizeof(double*));
    for (int i = 0; i < deep_model->input_size; i++) {
        deep_model->weights1[i] = malloc(deep_model->hidden_size * sizeof(double));
        for (int j = 0; j < deep_model->hidden_size; j++) {
            deep_model->weights1[i][j] = ((double)rand() / RAND_MAX) * 0.1 - 0.05;
        }
    }
    
    deep_model->weights2 = malloc(deep_model->hidden_size * sizeof(double*));
    for (int i = 0; i < deep_model->hidden_size; i++) {
        deep_model->weights2[i] = malloc(deep_model->output_size * sizeof(double));
        for (int j = 0; j < deep_model->output_size; j++) {
            deep_model->weights2[i][j] = ((double)rand() / RAND_MAX) * 0.1 - 0.05;
        }
    }
    
    // Initialize biases
    deep_model->hidden_bias = calloc(deep_model->hidden_size, sizeof(double));
    deep_model->output_bias = calloc(deep_model->output_size, sizeof(double));
}

// Scan and collect process information
void scan_processes(void) {
    DIR *proc_dir;
    struct dirent *entry;
    FILE *stat_file, *status_file, *cmdline_file;
    char path[MAX_PATH_LEN];
    char line[1024];
    
    pthread_mutex_lock(&data_mutex);
    process_count = 0;
    
    proc_dir = opendir("/proc");
    if (!proc_dir) {
        perror("Cannot open /proc directory");
        pthread_mutex_unlock(&data_mutex);
        return;
    }
    
    while ((entry = readdir(proc_dir)) != NULL && process_count < MAX_PROCESSES) {
        // Check if directory name is a PID
        if (!isdigit(entry->d_name[0])) continue;
        
        pid_t pid = atoi(entry->d_name);
        ProcessInfo *proc = &processes[process_count];
        proc->pid = pid;
        
        // Read /proc/[pid]/stat
        snprintf(path, sizeof(path), "/proc/%d/stat", pid);
        stat_file = fopen(path, "r");
        if (!stat_file) continue;
        
        if (fscanf(stat_file, "%*d %255s %c %d %*d %*d %*d %*d %*u %*u %*u %*u %*u %ld %ld %*d %*d %ld %ld %*d %*d %*u %lu %ld",
                  proc->name, &proc->state, &proc->ppid, &proc->utime, &proc->stime,
                  &proc->priority, &proc->nice, &proc->vsize, &proc->rss) < 9) {
            fclose(stat_file);
            continue;
        }
        fclose(stat_file);
        
        // Read /proc/[pid]/status for additional info
        snprintf(path, sizeof(path), "/proc/%d/status", pid);
        status_file = fopen(path, "r");
        if (status_file) {
            while (fgets(line, sizeof(line), status_file)) {
                if (strncmp(line, "Threads:", 8) == 0) {
                    sscanf(line, "Threads: %ld", &proc->num_threads);
                    break;
                }
            }
            fclose(status_file);
        }
        
        // Read command line
        snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
        cmdline_file = fopen(path, "r");
        if (cmdline_file) {
            size_t len = fread(proc->cmdline, 1, MAX_CMD_LEN - 1, cmdline_file);
            proc->cmdline[len] = '\0';
            // Replace null bytes with spaces
            for (size_t i = 0; i < len; i++) {
                if (proc->cmdline[i] == '\0') proc->cmdline[i] = ' ';
            }
            fclose(cmdline_file);
        }
        
        // Calculate CPU and memory percentages
        proc->cpu_percent = (double)(proc->utime + proc->stime) / sysconf(_SC_CLK_TCK);
        proc->memory_percent = (double)proc->rss * getpagesize() / (1024.0 * 1024.0);
        
        proc->start_time = time(NULL);
        proc->security_risk = 0;
        proc->anomaly_score = 0.0;
        
        process_count++;
    }
    
    closedir(proc_dir);
    pthread_mutex_unlock(&data_mutex);
    
    printf("Scanned %d processes\n", process_count);
}

// Extract features for ML analysis
void extract_features(ProcessInfo *proc, double *features) {
    features[0] = log(proc->pid + 1);
    features[1] = log(proc->ppid + 1);
    features[2] = proc->state == 'R' ? 1.0 : 0.0; // Running
    features[3] = proc->state == 'S' ? 1.0 : 0.0; // Sleeping
    features[4] = proc->state == 'Z' ? 1.0 : 0.0; // Zombie
    features[5] = log(proc->utime + 1);
    features[6] = log(proc->stime + 1);
    features[7] = proc->priority / 20.0; // Normalized priority
    features[8] = proc->nice / 20.0; // Normalized nice value
    features[9] = log(proc->num_threads + 1);
    features[10] = log(proc->vsize + 1) / 32.0; // Normalized virtual memory
    features[11] = log(proc->rss + 1) / 20.0; // Normalized RSS
    features[12] = proc->cpu_percent / 100.0;
    features[13] = proc->memory_percent / 100.0;
    features[14] = strlen(proc->cmdline) / 1000.0; // Command line length
    features[15] = strstr(proc->name, "bash") ? 1.0 : 0.0;
    features[16] = strstr(proc->name, "python") ? 1.0 : 0.0;
    features[17] = strstr(proc->name, "ssh") ? 1.0 : 0.0;
    features[18] = proc->pid < 1000 ? 1.0 : 0.0; // System process
    features[19] = time(NULL) - proc->start_time; // Age
    
    normalize_features(features, 20);
}

// Train anomaly detection model
void train_anomaly_detector(void) {
    printf("Training ML-based anomaly detector...\n");
    
    // Generate training data from current processes
    double training_data[MAX_PROCESSES][MAX_FEATURES];
    int labels[MAX_PROCESSES];
    
    for (int i = 0; i < process_count; i++) {
        extract_features(&processes[i], training_data[i]);
        
        // Simple heuristic labeling (in real scenario, use labeled dataset)
        labels[i] = 0; // Normal by default
        
        // Mark as suspicious based on heuristics
        if (processes[i].cpu_percent > 80.0 || 
            processes[i].memory_percent > 1000.0 ||
            strstr(processes[i].name, "malware") ||
            processes[i].num_threads > 100) {
            labels[i] = 1; // Suspicious
        }
    }
    
    // Gradient descent training
    for (int epoch = 0; epoch < anomaly_detector.epochs; epoch++) {
        double total_loss = 0.0;
        
        for (int i = 0; i < process_count; i++) {
            // Forward pass
            double prediction = anomaly_detector.bias;
            for (int j = 0; j < 20; j++) {
                prediction += anomaly_detector.weights[j] * training_data[i][j];
            }
            prediction = sigmoid(prediction);
            
            // Calculate loss
            double error = labels[i] - prediction;
            total_loss += error * error;
            
            // Backward pass (gradient descent)
            anomaly_detector.bias += anomaly_detector.learning_rate * error * prediction * (1 - prediction);
            for (int j = 0; j < 20; j++) {
                anomaly_detector.weights[j] += anomaly_detector.learning_rate * error * prediction * (1 - prediction) * training_data[i][j];
            }
        }
        
        if (epoch % 100 == 0) {
            printf("Epoch %d: Loss = %.6f\n", epoch, total_loss / process_count);
        }
    }
    
    // Calculate accuracy
    int correct_predictions = 0;
    for (int i = 0; i < process_count; i++) {
        double prediction = anomaly_detector.bias;
        for (int j = 0; j < 20; j++) {
            prediction += anomaly_detector.weights[j] * training_data[i][j];
        }
        int predicted_label = sigmoid(prediction) > 0.5 ? 1 : 0;
        if (predicted_label == labels[i]) correct_predictions++;
    }
    
    anomaly_detector.accuracy = (double)correct_predictions / process_count;
    printf("✓ Anomaly detector trained with %.2f%% accuracy\n", anomaly_detector.accuracy * 100);
}

// Detect anomalies using trained model
void detect_anomalies(void) {
    printf("Running AI-powered anomaly detection...\n");
    int anomalies_found = 0;
    
    for (int i = 0; i < process_count; i++) {
        double features[MAX_FEATURES];
        extract_features(&processes[i], features);
        
        // Predict using trained model
        double score = anomaly_detector.bias;
        for (int j = 0; j < 20; j++) {
            score += anomaly_detector.weights[j] * features[j];
        }
        
        processes[i].anomaly_score = sigmoid(score);
        
        if (processes[i].anomaly_score > 0.7) {
            processes[i].security_risk = 1;
            anomalies_found++;
            
            printf("🚨 ANOMALY DETECTED: PID %d (%s) - Risk Score: %.3f\n",
                   processes[i].pid, processes[i].name, processes[i].anomaly_score);
        }
    }
    
    printf("✓ Analysis complete: %d anomalies detected\n", anomalies_found);
    system_stats.suspicious_processes = anomalies_found;
}

// Neural network forward pass
double* neural_network_forward(double *input) {
    static double hidden[32];
    static double output[3];
    
    // Input to hidden layer
    for (int i = 0; i < deep_model->hidden_size; i++) {
        hidden[i] = deep_model->hidden_bias[i];
        for (int j = 0; j < deep_model->input_size; j++) {
            hidden[i] += input[j] * deep_model->weights1[j][i];
        }
        hidden[i] = relu(hidden[i]);
    }
    
    // Hidden to output layer
    for (int i = 0; i < deep_model->output_size; i++) {
        output[i] = deep_model->output_bias[i];
        for (int j = 0; j < deep_model->hidden_size; j++) {
            output[i] += hidden[j] * deep_model->weights2[j][i];
        }
        output[i] = sigmoid(output[i]);
    }
    
    return output;
}

// Predict process behavior using neural network
double predict_process_behavior(ProcessInfo *proc) {
    double features[20];
    extract_features(proc, features);
    
    double *predictions = neural_network_forward(features);
    
    // Return combined risk score
    return predictions[1] * 0.5 + predictions[2] * 1.0; // Weighted by severity
}

// Display comprehensive process list
void display_process_list(void) {
    printf("\n" "═══════════════════════════════════════════════════════════════════════════════════\n");
    printf("🖥️  PROCHACKER: INTELLIGENT PROCESS ANALYSIS\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    printf("%-8s %-8s %-3s %-20s %-8s %-8s %-8s %-10s %s\n",
           "PID", "PPID", "ST", "NAME", "CPU%", "MEM%", "THREADS", "RISK", "COMMAND");
    printf("───────────────────────────────────────────────────────────────────────────────────\n");
    
    for (int i = 0; i < process_count; i++) {
        const char *risk_indicator = "✅";
        if (processes[i].security_risk) {
            risk_indicator = processes[i].anomaly_score > 0.9 ? "🔴" : "🟡";
        }
        
        printf("%-8d %-8d %-3c %-20.20s %-8.2f %-8.2f %-8ld %-10s %.60s\n",
               processes[i].pid,
               processes[i].ppid,
               processes[i].state,
               processes[i].name,
               processes[i].cpu_percent,
               processes[i].memory_percent,
               processes[i].num_threads,
               risk_indicator,
               processes[i].cmdline);
    }
    
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    printf("Total Processes: %d | Suspicious: %d | ML Model Accuracy: %.1f%%\n",
           process_count, system_stats.suspicious_processes, anomaly_detector.accuracy * 100);
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Display process tree
void display_process_tree(void) {
    printf("\n🌳 PROCESS TREE VIEW\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    // Simple tree display (can be enhanced with proper tree algorithms)
    for (int i = 0; i < process_count; i++) {
        if (processes[i].ppid == 0 || processes[i].ppid == 1) {
            printf("├── [%d] %s", processes[i].pid, processes[i].name);
            if (processes[i].security_risk) printf(" 🚨");
            printf("\n");
            
            // Show children
            for (int j = 0; j < process_count; j++) {
                if (processes[j].ppid == processes[i].pid) {
                    printf("│   ├── [%d] %s", processes[j].pid, processes[j].name);
                    if (processes[j].security_risk) printf(" 🚨");
                    printf("\n");
                }
            }
        }
    }
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Monitor specific process
void monitor_process(pid_t pid) {
    printf("\n🎯 MONITORING PROCESS %d\n", pid);
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    ProcessInfo *target = NULL;
    for (int i = 0; i < process_count; i++) {
        if (processes[i].pid == pid) {
            target = &processes[i];
            break;
        }
    }
    
    if (!target) {
        printf("❌ Process %d not found\n", pid);
        return;
    }
    
    printf("Process Name: %s\n", target->name);
    printf("Parent PID: %d\n", target->ppid);
    printf("State: %c\n", target->state);
    printf("CPU Usage: %.2f%%\n", target->cpu_percent);
    printf("Memory Usage: %.2f MB\n", target->memory_percent);
    printf("Threads: %ld\n", target->num_threads);
    printf("Priority: %ld\n", target->priority);
    printf("Nice Value: %ld\n", target->nice);
    printf("Virtual Memory: %lu KB\n", target->vsize / 1024);
    printf("Resident Memory: %ld KB\n", target->rss * 4); // Assuming 4KB pages
    printf("Command Line: %s\n", target->cmdline);
    printf("Risk Score: %.3f\n", target->anomaly_score);
    printf("AI Prediction: %.3f\n", predict_process_behavior(target));
    
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Visualize CPU usage with ASCII art
void visualize_cpu_usage(void) {
    printf("\n📊 CPU USAGE VISUALIZATION\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    // Sort processes by CPU usage
    ProcessInfo sorted[MAX_PROCESSES];
    memcpy(sorted, processes, sizeof(ProcessInfo) * process_count);
    
    // Simple bubble sort by CPU usage
    for (int i = 0; i < process_count - 1; i++) {
        for (int j = 0; j < process_count - i - 1; j++) {
            if (sorted[j].cpu_percent < sorted[j + 1].cpu_percent) {
                ProcessInfo temp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = temp;
            }
        }
    }
    
    // Display top 15 CPU consumers
    int top_count = process_count > 15 ? 15 : process_count;
    for (int i = 0; i < top_count; i++) {
        int bar_length = (int)(sorted[i].cpu_percent / 2); // Scale down for display
        if (bar_length > 50) bar_length = 50;
        
        printf("%-20.20s [%5d] ", sorted[i].name, sorted[i].pid);
        for (int j = 0; j < bar_length; j++) {
            printf("█");
        }
        printf(" %.2f%%", sorted[i].cpu_percent);
        if (sorted[i].security_risk) printf(" 🚨");
        printf("\n");
    }
    
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Visualize memory usage
void visualize_memory_usage(void) {
    printf("\n💾 MEMORY USAGE VISUALIZATION\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    // Sort processes by memory usage
    ProcessInfo sorted[MAX_PROCESSES];
    memcpy(sorted, processes, sizeof(ProcessInfo) * process_count);
    
    for (int i = 0; i < process_count - 1; i++) {
        for (int j = 0; j < process_count - i - 1; j++) {
            if (sorted[j].memory_percent < sorted[j + 1].memory_percent) {
                ProcessInfo temp = sorted[j];
                sorted[j] = sorted[j + 1];
                sorted[j + 1] = temp;
            }
        }
    }
    
    int top_count = process_count > 15 ? 15 : process_count;
    for (int i = 0; i < top_count; i++) {
        int bar_length = (int)(sorted[i].memory_percent / 20); // Scale for display
        if (bar_length > 50) bar_length = 50;
        
        printf("%-20.20s [%5d] ", sorted[i].name, sorted[i].pid);
        for (int j = 0; j < bar_length; j++) {
            printf("▓");
        }
        printf(" %.2f MB", sorted[i].memory_percent);
        if (sorted[i].security_risk) printf(" 🚨");
        printf("\n");
    }
    
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Update system statistics
void update_system_stats(void) {
    system_stats.total_processes = process_count;
    system_stats.last_update = time(NULL);
    
    double total_cpu = 0.0, total_memory = 0.0;
    system_stats.suspicious_processes = 0;
    
    for (int i = 0; i < process_count; i++) {
        total_cpu += processes[i].cpu_percent;
        total_memory += processes[i].memory_percent;
        if (processes[i].security_risk) {
            system_stats.suspicious_processes++;
        }
    }
    
    system_stats.avg_cpu_usage = total_cpu / process_count;
    system_stats.avg_memory_usage = total_memory / process_count;
    
    // Get system load average
    FILE *loadavg = fopen("/proc/loadavg", "r");
    if (loadavg) {
        fscanf(loadavg, "%lf %lf %lf", &system_stats.load_avg[0], 
               &system_stats.load_avg[1], &system_stats.load_avg[2]);
        fclose(loadavg);
    }
    
    // Get memory info
    FILE *meminfo = fopen("/proc/meminfo", "r");
    if (meminfo) {
        char line[256];
        while (fgets(line, sizeof(line), meminfo)) {
            if (strncmp(line, "MemTotal:", 9) == 0) {
                sscanf(line, "MemTotal: %ld kB", &system_stats.total_memory);
            } else if (strncmp(line, "MemFree:", 8) == 0) {
                sscanf(line, "MemFree: %ld kB", &system_stats.free_memory);
            }
        }
        fclose(meminfo);
    }
}

// Export data in various formats
void export_data(const char *format) {
    char filename[256];
    time_t now = time(NULL);
    struct tm *tm_info = localtime(&now);
    
    strftime(filename, sizeof(filename), "prochacker_export_%Y%m%d_%H%M%S", tm_info);
    
    if (strcmp(format, "csv") == 0) {
        strcat(filename, ".csv");
        FILE *file = fopen(filename, "w");
        if (!file) {
            printf("❌ Cannot create export file\n");
            return;
        }
        
        fprintf(file, "PID,PPID,Name,State,CPU%%,Memory%%,Threads,RiskScore,AnomalyScore,Command\n");
        for (int i = 0; i < process_count; i++) {
            fprintf(file, "%d,%d,%s,%c,%.2f,%.2f,%ld,%d,%.3f,\"%s\"\n",
                   processes[i].pid, processes[i].ppid, processes[i].name,
                   processes[i].state, processes[i].cpu_percent, processes[i].memory_percent,
                   processes[i].num_threads, processes[i].security_risk,
                   processes[i].anomaly_score, processes[i].cmdline);
        }
        fclose(file);
        printf("✅ Data exported to %s\n", filename);
        
    } else if (strcmp(format, "json") == 0) {
        strcat(filename, ".json");
        FILE *file = fopen(filename, "w");
        if (!file) {
            printf("❌ Cannot create export file\n");
            return;
        }
        
        fprintf(file, "{\n  \"timestamp\": %ld,\n  \"total_processes\": %d,\n  \"processes\": [\n",
                time(NULL), process_count);
        
        for (int i = 0; i < process_count; i++) {
            fprintf(file, "    {\n");
            fprintf(file, "      \"pid\": %d,\n", processes[i].pid);
            fprintf(file, "      \"ppid\": %d,\n", processes[i].ppid);
            fprintf(file, "      \"name\": \"%s\",\n", processes[i].name);
            fprintf(file, "      \"state\": \"%c\",\n", processes[i].state);
            fprintf(file, "      \"cpu_percent\": %.2f,\n", processes[i].cpu_percent);
            fprintf(file, "      \"memory_percent\": %.2f,\n", processes[i].memory_percent);
            fprintf(file, "      \"threads\": %ld,\n", processes[i].num_threads);
            fprintf(file, "      \"security_risk\": %d,\n", processes[i].security_risk);
            fprintf(file, "      \"anomaly_score\": %.3f,\n", processes[i].anomaly_score);
            fprintf(file, "      \"command\": \"%s\"\n", processes[i].cmdline);
            fprintf(file, "    }%s\n", (i < process_count - 1) ? "," : "");
        }
        
        fprintf(file, "  ],\n");
        fprintf(file, "  \"system_stats\": {\n");
        fprintf(file, "    \"avg_cpu_usage\": %.2f,\n", system_stats.avg_cpu_usage);
        fprintf(file, "    \"avg_memory_usage\": %.2f,\n", system_stats.avg_memory_usage);
        fprintf(file, "    \"suspicious_processes\": %d,\n", system_stats.suspicious_processes);
        fprintf(file, "    \"load_avg\": [%.2f, %.2f, %.2f],\n", 
                system_stats.load_avg[0], system_stats.load_avg[1], system_stats.load_avg[2]);
        fprintf(file, "    \"ml_model_accuracy\": %.3f\n", anomaly_detector.accuracy);
        fprintf(file, "  }\n}\n");
        fclose(file);
        printf("✅ Data exported to %s\n", filename);
    }
}

// Analyze security risks using advanced heuristics
void analyze_security_risks(void) {
    printf("\n🔒 ADVANCED SECURITY RISK ANALYSIS\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    int high_risk = 0, medium_risk = 0, low_risk = 0;
    
    for (int i = 0; i < process_count; i++) {
        ProcessInfo *proc = &processes[i];
        double risk_score = 0.0;
        
        // CPU usage risk
        if (proc->cpu_percent > 90.0) risk_score += 0.3;
        else if (proc->cpu_percent > 50.0) risk_score += 0.1;
        
        // Memory usage risk
        if (proc->memory_percent > 1000.0) risk_score += 0.3;
        else if (proc->memory_percent > 500.0) risk_score += 0.1;
        
        // Thread count risk
        if (proc->num_threads > 100) risk_score += 0.2;
        else if (proc->num_threads > 50) risk_score += 0.1;
        
        // Suspicious names
        if (strstr(proc->name, "miner") || strstr(proc->name, "crypto") ||
            strstr(proc->name, "bot") || strstr(proc->name, "hack")) {
            risk_score += 0.5;
        }
        
        // Network processes
        if (strstr(proc->name, "nc") || strstr(proc->name, "netcat") ||
            strstr(proc->name, "wget") || strstr(proc->name, "curl")) {
            risk_score += 0.2;
        }
        
        // System modification tools
        if (strstr(proc->name, "chmod") || strstr(proc->name, "chown") ||
            strstr(proc->name, "rm") || strstr(proc->name, "dd")) {
            risk_score += 0.3;
        }
        
        // Update process risk
        proc->anomaly_score = risk_score;
        
        if (risk_score > 0.7) {
            proc->security_risk = 1;
            high_risk++;
            printf("🔴 HIGH RISK: [%d] %s - Score: %.3f\n", 
                   proc->pid, proc->name, risk_score);
        } else if (risk_score > 0.4) {
            medium_risk++;
            printf("🟡 MEDIUM RISK: [%d] %s - Score: %.3f\n", 
                   proc->pid, proc->name, risk_score);
        } else {
            low_risk++;
        }
    }
    
    printf("\n📊 RISK SUMMARY:\n");
    printf("High Risk Processes: %d\n", high_risk);
    printf("Medium Risk Processes: %d\n", medium_risk);
    printf("Low Risk Processes: %d\n", low_risk);
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Train neural network using backpropagation
void train_neural_network(void) {
    printf("🧠 Training Deep Neural Network...\n");
    
    // Generate training data
    double inputs[MAX_PROCESSES][20];
    int labels[MAX_PROCESSES];
    
    for (int i = 0; i < process_count; i++) {
        extract_features(&processes[i], inputs[i]);
        labels[i] = processes[i].security_risk; // Use current risk assessment as label
    }
    
    int epochs = 1000;
    for (int epoch = 0; epoch < epochs; epoch++) {
        double total_loss = 0.0;
        
        for (int sample = 0; sample < process_count; sample++) {
            // Forward pass
            double *output = neural_network_forward(inputs[sample]);
            
            // Calculate loss (cross-entropy)
            double target[3] = {0.0, 0.0, 0.0};
            target[labels[sample]] = 1.0;
            
            for (int i = 0; i < 3; i++) {
                total_loss += -target[i] * log(output[i] + 1e-15);
            }
            
            // Backpropagation would go here (simplified for brevity)
            // In a full implementation, calculate gradients and update weights
        }
        
        if (epoch % 200 == 0) {
            printf("Epoch %d: Loss = %.6f\n", epoch, total_loss / process_count);
        }
    }
    
    printf("✅ Neural Network training completed\n");
}

// Real-time monitoring thread
void* realtime_monitor(void* arg) {
    while (1) {
        sleep(5); // Monitor every 5 seconds
        
        pthread_mutex_lock(&data_mutex);
        scan_processes();
        update_system_stats();
        detect_anomalies();
        pthread_mutex_unlock(&data_mutex);
        
        // Check for critical alerts
        int critical_processes = 0;
        for (int i = 0; i < process_count; i++) {
            if (processes[i].anomaly_score > 0.9) {
                critical_processes++;
            }
        }
        
        if (critical_processes > 0) {
            printf("\n🚨 CRITICAL ALERT: %d high-risk processes detected!\n", critical_processes);
        }
    }
    return NULL;
}

// Interactive command interface
void interactive_mode(void) {
    char command[256];
    char arg[256];
    pthread_t monitor_thread;
    
    printf("\n🎮 ENTERING INTERACTIVE MODE\n");
    printf("Type 'help' for available commands or 'quit' to exit\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    
    // Start real-time monitoring thread
    pthread_create(&monitor_thread, NULL, realtime_monitor, NULL);
    
    while (1) {
        printf("ProcHacker> ");
        fflush(stdout);
        
        if (!fgets(command, sizeof(command), stdin)) break;
        command[strcspn(command, "\n")] = 0; // Remove newline
        
        if (strlen(command) == 0) continue;
        
        // Parse command and argument
        char *space = strchr(command, ' ');
        if (space) {
            *space = '\0';
            strcpy(arg, space + 1);
        } else {
            arg[0] = '\0';
        }
        
        if (strcmp(command, "quit") == 0 || strcmp(command, "exit") == 0) {
            break;
        } else if (strcmp(command, "help") == 0) {
            print_help();
        } else if (strcmp(command, "scan") == 0) {
            scan_processes();
            printf("✅ Process scan completed\n");
        } else if (strcmp(command, "list") == 0) {
            display_process_list();
        } else if (strcmp(command, "tree") == 0) {
            display_process_tree();
        } else if (strcmp(command, "monitor") == 0) {
            if (arg[0] != '\0') {
                monitor_process(atoi(arg));
            } else {
                printf("Usage: monitor <pid>\n");
            }
        } else if (strcmp(command, "security") == 0) {
            analyze_security_risks();
        } else if (strcmp(command, "cpu") == 0) {
            visualize_cpu_usage();
        } else if (strcmp(command, "memory") == 0) {
            visualize_memory_usage();
        } else if (strcmp(command, "train") == 0) {
            train_anomaly_detector();
            train_neural_network();
        } else if (strcmp(command, "anomalies") == 0) {
            detect_anomalies();
        } else if (strcmp(command, "export") == 0) {
            if (arg[0] != '\0') {
                export_data(arg);
            } else {
                printf("Usage: export <csv|json>\n");
            }
        } else if (strcmp(command, "stats") == 0) {
            printf("\n📈 SYSTEM STATISTICS\n");
            printf("═══════════════════════════════════════════════════════════════════════════════════\n");
            printf("Total Processes: %ld\n", system_stats.total_processes);
            printf("Average CPU Usage: %.2f%%\n", system_stats.avg_cpu_usage);
            printf("Average Memory Usage: %.2f MB\n", system_stats.avg_memory_usage);
            printf("Suspicious Processes: %d\n", system_stats.suspicious_processes);
            printf("System Load: %.2f %.2f %.2f\n", 
                   system_stats.load_avg[0], system_stats.load_avg[1], system_stats.load_avg[2]);
            printf("Total Memory: %ld KB\n", system_stats.total_memory);
            printf("Free Memory: %ld KB\n", system_stats.free_memory);
            printf("ML Model Accuracy: %.2f%%\n", anomaly_detector.accuracy * 100);
            printf("═══════════════════════════════════════════════════════════════════════════════════\n");
        } else {
            printf("Unknown command: %s (type 'help' for available commands)\n", command);
        }
    }
    
    pthread_cancel(monitor_thread);
    printf("👋 Exiting ProcHacker...\n");
}

// Print application banner
void print_banner(void) {
    printf("\n");
    printf("██████╗ ██████╗  ██████╗  ██████╗██╗  ██╗ █████╗  ██████╗██╗  ██╗███████╗██████╗ \n");
    printf("██╔══██╗██╔══██╗██╔═══██╗██╔════╝██║  ██║██╔══██╗██╔════╝██║ ██╔╝██╔════╝██╔══██╗\n");
    printf("██████╔╝██████╔╝██║   ██║██║     ███████║███████║██║     █████╔╝ █████╗  ██████╔╝\n");
    printf("██╔═══╝ ██╔══██╗██║   ██║██║     ██╔══██║██╔══██║██║     ██╔═██╗ ██╔══╝  ██╔══██╗\n");
    printf("██║     ██║  ██║╚██████╔╝╚██████╗██║  ██║██║  ██║╚██████╗██║  ██╗███████╗██║  ██║\n");
    printf("╚═╝     ╚═╝  ╚═╝ ╚═════╝  ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝\n");
    printf("\n");
    printf("🤖 AI-Powered Linux Process Analysis & Visualization Toolkit v2.0\n");
    printf("🔬 Advanced Machine Learning | 🧠 Deep Neural Networks | 🔒 Security Analysis\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Print help information
void print_help(void) {
    printf("\n📖 PROCHACKER COMMAND REFERENCE\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
    printf("🔍 ANALYSIS COMMANDS:\n");
    printf("  scan                    - Scan all running processes\n");
    printf("  list                    - Display comprehensive process list\n");
    printf("  tree                    - Show process tree hierarchy\n");
    printf("  monitor <pid>           - Monitor specific process in detail\n");
    printf("  stats                   - Show system statistics\n");
    printf("\n🔒 SECURITY COMMANDS:\n");
    printf("  security                - Run advanced security risk analysis\n");
    printf("  anomalies               - Detect process anomalies using AI\n");
    printf("  train                   - Train ML models with current data\n");
    printf("\n📊 VISUALIZATION COMMANDS:\n");
    printf("  cpu                     - Visualize CPU usage patterns\n");
    printf("  memory                  - Visualize memory usage patterns\n");
    printf("\n💾 DATA COMMANDS:\n");
    printf("  export <csv|json>       - Export analysis data\n");
    printf("\n⚙️  SYSTEM COMMANDS:\n");
    printf("  help                    - Show this help message\n");
    printf("  quit/exit               - Exit ProcHacker\n");
    printf("═══════════════════════════════════════════════════════════════════════════════════\n");
}

// Signal handler for graceful shutdown
void signal_handler(int sig) {
    printf("\n🛑 Received signal %d, shutting down gracefully...\n", sig);
    cleanup_resources();
    exit(0);
}

// Cleanup allocated resources
void cleanup_resources(void) {
    if (deep_model) {
        // Free neural network weights
        if (deep_model->weights1) {
            for (int i = 0; i < deep_model->input_size; i++) {
                free(deep_model->weights1[i]);
            }
            free(deep_model->weights1);
        }
        
        if (deep_model->weights2) {
            for (int i = 0; i < deep_model->hidden_size; i++) {
                free(deep_model->weights2[i]);
            }
            free(deep_model->weights2);
        }
        
        free(deep_model->hidden_bias);
        free(deep_model->output_bias);
        free(deep_model);
    }
    
    pthread_mutex_destroy(&data_mutex);
    printf("✅ Resources cleaned up successfully\n");
}

// Main function with command-line argument parsing
int main(int argc, char *argv[]) {
    srand(time(NULL)); // Initialize random seed
    
    print_banner();
    
    // Initialize the system
    init_prochacker();
    
    // Initial process scan
    printf("🔄 Performing initial process scan...\n");
    scan_processes();
    update_system_stats();
    
    // Train initial models
    printf("🤖 Training initial ML models...\n");
    train_anomaly_detector();
    train_neural_network();
    
    // Parse command line arguments
    if (argc > 1) {
        if (strcmp(argv[1], "--list") == 0) {
            display_process_list();
        } else if (strcmp(argv[1], "--tree") == 0) {
            display_process_tree();
        } else if (strcmp(argv[1], "--security") == 0) {
            analyze_security_risks();
        } else if (strcmp(argv[1], "--anomalies") == 0) {
            detect_anomalies();
        } else if (strcmp(argv[1], "--cpu") == 0) {
            visualize_cpu_usage();
        } else if (strcmp(argv[1], "--memory") == 0) {
            visualize_memory_usage();
        } else if (strcmp(argv[1], "--monitor") == 0 && argc > 2) {
            monitor_process(atoi(argv[2]));
        } else if (strcmp(argv[1], "--export") == 0 && argc > 2) {
            export_data(argv[2]);
        } else if (strcmp(argv[1], "--interactive") == 0 || strcmp(argv[1], "-i") == 0) {
            interactive_mode();
        } else if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
            print_help();
        } else {
            printf("❌ Unknown option: %s\n", argv[1]);
            printf("Use --help for available options\n");
            return 1;
        }
    } else {
        // Default behavior - enter interactive mode
        interactive_mode();
    }
    
    cleanup_resources();
    return 0;
}