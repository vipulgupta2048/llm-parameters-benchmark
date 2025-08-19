/*
Copyright © 2025 NAME HERE <EMAIL ADDRESS>
*/
package main

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"os"

	"github.com/tmc/langchaingo/llms/googleai"
	"github.com/tmc/langchaingo/llms/openai"
	// "github.com/tmc/langchaingo/embeddings"
	// "github.com/tmc/langchaingo/llms"
	// "github.com/tmc/langchaingo/schema"
	// "github.com/tmc/langchaingo/vectorstores/weaviate"
)

type ModelConfig struct {
	Provider        string          `json:"provider"`
	ModelName       string          `json:"model_name"`
	DisplayName     string          `json:"display_name"`
	Description     string          `json:"description"`
	Type            string          `json:"type"`
	APIConfig       APIConfig       `json:"api_config"`
	ModelParameters ModelParameters `json:"model_parameters"`
	Capabilities    Capabilities    `json:"capabilities"`
	Enabled         bool            `json:"enabled"`
	TopP            float64         `json:"top_p"`
	StopSequences   []string        `json:"stop_sequences"`
}

func (m ModelConfig) OpenAIProvider() string {
	llm, err := openai.New(openai.WithToken("your-api-key"))
	if err != nil {
		fmt.Println("Error creating OpenAI client:", err)
		return ""
	}
	return llm
}

func (m ModelConfig) GeminiProvider(ctx *context.Context) string {
	apiKey := cmp.Or(os.Getenv("GEMINI_API_KEY"), m.APIConfig.APIKeyEnv)

	llm, err := googleai.New(
		context.Background(),
		googleai.WithAPIKey(apiKey),
		googleai.WithAPIKey(GEMINI_API_KEY),
	)

	if err != nil {
		fmt.Println("Error creating OpenAI client:", err)
		return ""
	}
	return llm
}

func main() {
	ctx := context.Background()
	jsonFile, err := os.Open("LLM.json")
	if err != nil {
		fmt.Println(err)
		return
	}
	defer jsonFile.Close()
	byteValue, _ := io.ReadAll(jsonFile)

	// fmt.Println(byteValue)

	// name := os.Args[1]
	// fmt.Printf("Hello, %s!\n", name)

}
