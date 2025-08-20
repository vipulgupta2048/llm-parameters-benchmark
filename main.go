/*
Copyright © 2025 NAME HERE <EMAIL ADDRESS>
*/
package main

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/googleai"
	"github.com/tmc/langchaingo/llms/ollama"
	"github.com/tmc/langchaingo/llms/openai"
)

type APIConfig struct {
	APIKeyEnv string `json:"api_key_env"`
	Timeout   int    `json:"timeout"`
}

type ModelParameters struct {
	Temperature    float64           `json:"temperature"`
	MaxTokens      int               `json:"max_tokens"`
	TopP           float64           `json:"top_p"`
	TopK           int               `json:"top_k"`
	StopSequences  []string          `json:"stop_sequences"`
	SafetySettings map[string]string `json:"safety_settings"`
}

type Capabilities struct {
	// Add capability fields as needed
}

// LLMConfig represents the JSON configuration structure
type LLMConfig struct {
	Models []ModelConfig `json:"models"`
}

// BenchmarkResult stores the result of each LLM request
type BenchmarkResult struct {
	ModelName    string        `json:"model_name"`
	Provider     string        `json:"provider"`
	DisplayName  string        `json:"display_name"`
	Response     string        `json:"response"`
	ResponseTime time.Duration `json:"response_time"`
	TokenCount   int           `json:"token_count"`
	Error        error         `json:"error,omitempty"`
	Success      bool          `json:"success"`
	Temperature  float64       `json:"temperature"`
	MaxTokens    int           `json:"max_tokens"`
	TopP         float64       `json:"top_p"`
	Timestamp    time.Time     `json:"timestamp"`
}

// BenchmarkSummary provides analysis of all results
type BenchmarkSummary struct {
	TotalRequests   int                   `json:"total_requests"`
	SuccessfulCount int                   `json:"successful_count"`
	FailedCount     int                   `json:"failed_count"`
	AverageTime     time.Duration         `json:"average_time"`
	FastestResponse time.Duration         `json:"fastest_response"`
	SlowestResponse time.Duration         `json:"slowest_response"`
	Results         []BenchmarkResult     `json:"results"`
	ModelComparison map[string]ModelStats `json:"model_comparison"`
}

type ModelStats struct {
	ResponseTime   time.Duration `json:"response_time"`
	TokenCount     int           `json:"token_count"`
	Success        bool          `json:"success"`
	ResponseLength int           `json:"response_length"`
}

const GEMINI_API_KEY = "your-gemini-api-key"

// Comprehensive benchmark prompt for LLM assessment
const BENCHMARK_PROMPT = `You are an AI assistant being evaluated for your reasoning, creativity, and technical knowledge. Please provide a comprehensive response to the following multi-faceted question:

Scenario: A startup is developing a sustainable smart city platform that integrates IoT sensors, renewable energy systems, and AI-driven traffic optimization. They need to:

1. Architecture Design: Propose a high-level system architecture that can handle real-time data from 100,000+ IoT sensors across a city of 2 million people.

2. Technical Implementation: Suggest the most appropriate technology stack, considering scalability, reliability, and cost-effectiveness. Include database choices, messaging systems, and cloud infrastructure.

3. AI Integration: Describe how machine learning models could be implemented for:
   - Predictive traffic flow optimization
   - Energy consumption forecasting
   - Anomaly detection in sensor networks

4. Sustainability Impact: Calculate the potential environmental benefits if this system reduces city-wide energy consumption by 15% and traffic congestion by 20%.

5. Creative Problem-Solving: Identify three potential challenges this system might face and propose innovative solutions for each.

Please structure your response clearly with numbered sections, provide specific examples where relevant, and explain your reasoning for key decisions. Aim for a balance between technical depth and practical applicability.`

type ModelConfig struct {
	Provider        string          `json:"provider"`
	ModelName       string          `json:"model"`
	DisplayName     string          `json:"display_name"`
	Description     string          `json:"description"`
	Type            string          `json:"type"`
	APIConfig       APIConfig       `json:"api_config"`
	ModelParameters ModelParameters `json:"model_parameters"`
	Capabilities    Capabilities    `json:"capabilities"`
	Enabled         bool            `json:"enabled"`
}

func (m ModelConfig) OpenAIProvider() (*openai.LLM, error) {
	opts := []openai.Option{
		openai.WithToken(cmp.Or(os.Getenv("OPENAI_API_KEY"), "your-api-key")),
		openai.WithModel(m.ModelName),
	}

	llm, err := openai.New(opts...)
	if err != nil {
		return nil, fmt.Errorf("error creating OpenAI client: %w", err)
	}
	return llm, nil
}

func (m ModelConfig) GeminiProvider(ctx context.Context) (*googleai.GoogleAI, error) {
	apiKey := cmp.Or(os.Getenv("GEMINI_API_KEY"), m.APIConfig.APIKeyEnv, GEMINI_API_KEY)

	opts := []googleai.Option{
		googleai.WithAPIKey(apiKey),
	}

	llm, err := googleai.New(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("error creating Gemini client: %w", err)
	}
	return llm, nil
}

// LocalProvider creates a local LLM provider using a custom server (compatible with Ollama and other local servers)
func (m ModelConfig) LocalProvider(serverURL string) (*ollama.LLM, error) {
	// Validate inputs
	if serverURL == "" {
		return nil, fmt.Errorf("server URL cannot be empty")
	}
	if m.ModelName == "" {
		return nil, fmt.Errorf("model name cannot be empty")
	}

	// Create options slice
	opts := []ollama.Option{
		ollama.WithModel(m.ModelName),
	}

	// Add server URL if provided (different from default localhost:11434)
	if serverURL != "http://localhost:11434" {
		opts = append(opts, ollama.WithServerURL(serverURL))
	}

	// Create the LLM instance
	llm, err := ollama.New(opts...)
	if err != nil {
		return nil, fmt.Errorf("error creating local provider client for server %s with model %s: %w",
			serverURL, m.ModelName, err)
	}

	return llm, nil
}

// loadLLMConfig reads and parses the LLM configuration from JSON file
func loadLLMConfig(filename string) (*LLMConfig, error) {
	file, err := os.Open(filename)
	if err != nil {
		return nil, fmt.Errorf("error opening config file: %w", err)
	}
	defer file.Close()

	data, err := io.ReadAll(file)
	if err != nil {
		return nil, fmt.Errorf("error reading config file: %w", err)
	}

	var config LLMConfig
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("error parsing JSON config: %w", err)
	}

	return &config, nil
}

// benchmarkModel sends a request to a specific LLM model and measures performance
func benchmarkModel(ctx context.Context, model ModelConfig, prompt string, resultChan chan<- BenchmarkResult, wg *sync.WaitGroup) {
	defer wg.Done()

	result := BenchmarkResult{
		ModelName:   model.ModelName,
		Provider:    model.Provider,
		DisplayName: model.DisplayName,
		Temperature: model.ModelParameters.Temperature,
		MaxTokens:   model.ModelParameters.MaxTokens,
		TopP:        model.ModelParameters.TopP,
		Timestamp:   time.Now(),
	}

	startTime := time.Now()

	// Create LLM instance based on provider
	var llmInstance llms.Model
	var err error

	switch model.Provider {
	case "Google":
		llmInstance, err = model.GeminiProvider(ctx)
	case "OpenAI":
		llmInstance, err = model.OpenAIProvider()
	case "Ollama", "Local":
		llmInstance, err = model.LocalProvider("http://localhost:11434")
	default:
		err = fmt.Errorf("unsupported provider: %s", model.Provider)
	}

	if err != nil {
		result.Error = err
		result.Success = false
		result.ResponseTime = time.Since(startTime)
		resultChan <- result
		return
	}

	// Create completion request with model parameters
	options := []llms.CallOption{
		llms.WithTemperature(model.ModelParameters.Temperature),
		llms.WithMaxTokens(model.ModelParameters.MaxTokens),
		llms.WithTopP(model.ModelParameters.TopP),
	}

	if len(model.ModelParameters.StopSequences) > 0 {
		options = append(options, llms.WithStopWords(model.ModelParameters.StopSequences))
	}

	// Send the request
	response, err := llmInstance.GenerateContent(ctx, []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{
				llms.TextPart(prompt),
			},
		},
	}, options...)

	result.ResponseTime = time.Since(startTime)

	if err != nil {
		result.Error = err
		result.Success = false
	} else {
		result.Success = true
		if len(response.Choices) > 0 {
			result.Response = response.Choices[0].Content
			result.TokenCount = len(result.Response) // Approximate token count
		}
	}

	resultChan <- result
}

// runConcurrentBenchmarks executes benchmarks for all models concurrently
func runConcurrentBenchmarks(ctx context.Context, models []ModelConfig, prompt string) (*BenchmarkSummary, error) {
	fmt.Printf("🚀 Starting concurrent LLM benchmarks for %d models...\n", len(models))

	resultChan := make(chan BenchmarkResult, len(models))
	var wg sync.WaitGroup

	// Start benchmarks concurrently
	for _, model := range models {
		wg.Add(1)
		go benchmarkModel(ctx, model, prompt, resultChan, &wg)
		fmt.Printf("📡 Launched benchmark for %s (%s)\n", model.DisplayName, model.Provider)
	}

	// Wait for all goroutines to complete
	go func() {
		wg.Wait()
		close(resultChan)
	}()

	// Collect results
	var results []BenchmarkResult
	var totalTime time.Duration
	successCount := 0
	failedCount := 0
	var fastestTime time.Duration = time.Hour // Initialize to a large value
	var slowestTime time.Duration

	for result := range resultChan {
		results = append(results, result)
		totalTime += result.ResponseTime

		if result.Success {
			successCount++
			if fastestTime > result.ResponseTime {
				fastestTime = result.ResponseTime
			}
			if slowestTime < result.ResponseTime {
				slowestTime = result.ResponseTime
			}
		} else {
			failedCount++
			fmt.Printf("❌ Error with %s: %v\n", result.DisplayName, result.Error)
		}

		fmt.Printf("✅ Completed %s: %v (Success: %t)\n",
			result.DisplayName, result.ResponseTime, result.Success)
	}

	// Calculate statistics
	averageTime := time.Duration(0)
	if len(results) > 0 {
		averageTime = totalTime / time.Duration(len(results))
	}

	// Create model comparison
	modelComparison := make(map[string]ModelStats)
	for _, result := range results {
		modelComparison[result.DisplayName] = ModelStats{
			ResponseTime:   result.ResponseTime,
			TokenCount:     result.TokenCount,
			Success:        result.Success,
			ResponseLength: len(result.Response),
		}
	}

	summary := &BenchmarkSummary{
		TotalRequests:   len(results),
		SuccessfulCount: successCount,
		FailedCount:     failedCount,
		AverageTime:     averageTime,
		FastestResponse: fastestTime,
		SlowestResponse: slowestTime,
		Results:         results,
		ModelComparison: modelComparison,
	}

	return summary, nil
}

// printBenchmarkSummary displays a comprehensive analysis of the benchmark results
func printBenchmarkSummary(summary *BenchmarkSummary) {
	fmt.Println("\n" + strings.Repeat("=", 80))
	fmt.Println("🎯 LLM BENCHMARK RESULTS SUMMARY")
	fmt.Println(strings.Repeat("=", 80))

	fmt.Printf("📊 Total Requests: %d\n", summary.TotalRequests)
	fmt.Printf("✅ Successful: %d\n", summary.SuccessfulCount)
	fmt.Printf("❌ Failed: %d\n", summary.FailedCount)
	fmt.Printf("⏱️  Average Response Time: %v\n", summary.AverageTime)
	fmt.Printf("🏃 Fastest Response: %v\n", summary.FastestResponse)
	fmt.Printf("🐌 Slowest Response: %v\n", summary.SlowestResponse)

	fmt.Println("\n" + strings.Repeat("-", 60))
	fmt.Println("📈 DETAILED MODEL PERFORMANCE")
	fmt.Println(strings.Repeat("-", 60))

	for _, result := range summary.Results {
		fmt.Printf("\n🤖 Model: %s (%s)\n", result.DisplayName, result.Provider)
		fmt.Printf("   ⏱️  Response Time: %v\n", result.ResponseTime)
		fmt.Printf("   🎯 Success: %t\n", result.Success)
		fmt.Printf("   🔢 Token Count: %d\n", result.TokenCount)
		fmt.Printf("   🌡️  Temperature: %.2f\n", result.Temperature)
		fmt.Printf("   📏 Max Tokens: %d\n", result.MaxTokens)

		if result.Error != nil {
			fmt.Printf("   ❌ Error: %v\n", result.Error)
		} else {
			responsePreview := result.Response
			if len(responsePreview) > 200 {
				responsePreview = responsePreview[:200] + "..."
			}
			fmt.Printf("   💬 Response Preview: %s\n", responsePreview)
		}
	}

	fmt.Println("\n" + strings.Repeat("-", 60))
	fmt.Println("💡 PERFORMANCE INSIGHTS")
	fmt.Println(strings.Repeat("-", 60))

	if summary.SuccessfulCount > 0 {
		fmt.Println("🎖️  Best Performing Models (by response time):")
		// Sort by response time for successful models
		successfulResults := []BenchmarkResult{}
		for _, result := range summary.Results {
			if result.Success {
				successfulResults = append(successfulResults, result)
			}
		}

		for i, result := range successfulResults {
			fmt.Printf("   %d. %s: %v\n", i+1, result.DisplayName, result.ResponseTime)
			if i >= 2 { // Show top 3
				break
			}
		}
	}

	fmt.Println("\n📝 RECOMMENDATIONS:")
	if summary.FastestResponse > 0 && summary.SlowestResponse > 0 {
		speedRatio := float64(summary.SlowestResponse) / float64(summary.FastestResponse)
		fmt.Printf("   • Speed variation: %.1fx difference between fastest and slowest\n", speedRatio)
	}

	if summary.FailedCount > 0 {
		fmt.Printf("   • %d models failed - check API keys and network connectivity\n", summary.FailedCount)
	}

	fmt.Printf("   • Consider adjusting temperature and max_tokens based on response quality\n")
	fmt.Printf("   • Monitor token usage for cost optimization\n")

	fmt.Println("\n" + strings.Repeat("=", 80))
}

// saveResults saves the benchmark results to a JSON file
func saveResults(summary *BenchmarkSummary) {
	timestamp := time.Now().Format("2006-01-02_15-04-05")
	filename := fmt.Sprintf("benchmark_results_%s.json", timestamp)

	data, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		fmt.Printf("❌ Error marshaling results: %v\n", err)
		return
	}

	err = os.WriteFile(filename, data, 0644)
	if err != nil {
		fmt.Printf("❌ Error saving results to file: %v\n", err)
		return
	}

	fmt.Printf("💾 Results saved to: %s\n", filename)
}

func main() {
	fmt.Println("🔥 LLM Concurrent Benchmarking System")
	fmt.Println("=====================================")

	// Load configuration from JSON file
	config, err := loadLLMConfig("LLM.json")
	if err != nil {
		fmt.Printf("❌ Error loading configuration: %v\n", err)
		return
	}

	fmt.Printf("📋 Loaded %d model configurations\n", len(config.Models))

	// Create context with timeout
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	// Display the benchmark prompt
	fmt.Println("\n📝 BENCHMARK PROMPT:")
	fmt.Println(strings.Repeat("-", 80))
	fmt.Printf("%s\n", BENCHMARK_PROMPT)
	fmt.Println(strings.Repeat("-", 80))

	// Run concurrent benchmarks
	summary, err := runConcurrentBenchmarks(ctx, config.Models, BENCHMARK_PROMPT)
	if err != nil {
		fmt.Printf("❌ Error running benchmarks: %v\n", err)
		return
	}

	// Display comprehensive results
	printBenchmarkSummary(summary)

	// Save results to file
	saveResults(summary)

	fmt.Println("\n🎉 Benchmarking completed successfully!")
}
