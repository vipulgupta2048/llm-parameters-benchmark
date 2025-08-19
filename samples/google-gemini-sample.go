package main

import (
	"io"
	"log"
	"net/http"
	"strings"
)

// const generativeModelName = "gemini-1.5-flash"
const GEMINI_API_KEY string = ""

func main() {
	// Create a new HTTP client
	client := &http.Client{}

	req, err := http.NewRequest("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent", nil)

	req.Header.Add("X-goog-api-key", GEMINI_API_KEY)
	req.Header.Add("Content-Type", "application/json")

	// send body in JSON format
	req.Body = io.NopCloser(strings.NewReader(`{"contents": [
      {
        "parts": [
          {
            "text": "Explain how AI works in a few words"
          }
        ]
      }
    ]}`))

	if err != nil {
		log.Fatalln(err)
	}

	res, err := client.Do(req)

	if err != nil {
		log.Fatalln(err)
	}

	body, err := io.ReadAll(res.Body)
	if err != nil {
		log.Fatalln(err)
	}
	//Convert the body to type string
	sb := string(body)
	log.Printf(sb)
}
