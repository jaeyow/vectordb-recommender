
+# Part 3: Frontend UI

A simple frontend to demonstrate the recommender system in action.

## Overview

This is a React-based frontend that allows you to:
- Browse users and get personalized recommendations
- Browse items and find similar products
- Visualize recommendation scores

## Quick Start

```bash
# Install dependencies
npm install

# Start development server
npm run dev
```

The app will be available at http://localhost:3000

## Docker

```bash
# Build and run with Docker
docker build -t recommender-frontend .
docker run -p 3000:3000 recommender-frontend
```

Or use the docker-compose from the project root:

```bash
docker-compose up frontend
```

## Configuration

The API endpoint can be configured via environment variable:

```
VITE_API_URL=http://localhost:8000
```

## Features

- **User Recommendations**: Select a user and see their personalized recommendations
- **Similar Items**: Click on any item to see similar products
- **Score Visualization**: Recommendation scores are displayed as progress bars
