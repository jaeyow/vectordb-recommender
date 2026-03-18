# Seeing Recommendations in Action: Building a React Frontend for pgvector

In Part 1, I trained a collaborative filtering model and stored embeddings in pgvector. In Part 2, I built a FastAPI service that queries those embeddings. Everything works — I've been testing with curl commands.

But here's the thing: recommendations are hard to evaluate from JSON responses. You need to *see* them. Click around. Watch the scores. Get a feel for whether the system is actually surfacing sensible suggestions.

So I built a simple frontend. Nothing fancy — just a React app where you can type in a user ID, see their recommendations, click on any item to find similar products, and watch the similarity scores rendered as progress bars. It's the kind of tool I wish I had every time I build a recommender.

In this article, I'll walk through building the UI and wiring it up to our API. Let's get into it.

## What We're Building

```
┌─────────────────────────────────────────────────────────────────┐
│                    VectorDB Recommender                         │
│               Collaborative filtering with pgvector             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   ┌──────────────────────┐    ┌──────────────────────┐         │
│   │  User Recommendations │    │    Similar Items     │         │
│   ├──────────────────────┤    ├──────────────────────┤         │
│   │ [user_id    ] [Get]  │    │ [item_id    ] [Find] │         │
│   │                      │    │                      │         │
│   │ 1. product_89  ████░ │    │ 1. product_156 ███░░ │         │
│   │ 2. product_156 ███░░ │    │ 2. product_203 ███░░ │         │
│   │ 3. product_42  ███░░ │    │ 3. product_77  ██░░░ │         │
│   │ ...                  │    │ ...                  │         │
│   └──────────────────────┘    └──────────────────────┘         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

Two panels side by side:
- **Left**: Enter a user ID, get their personalized recommendations
- **Right**: Enter an item ID (or click any item from the left), see similar items

The scores are visualized as progress bars so you can instantly see relative strengths. Click any item and it populates the right panel — a nice way to explore the embedding space.

## The Tech Stack

I'm keeping it simple:
- **React 18** for the UI
- **Vite** for fast development builds
- **Plain CSS** (no framework — this is a demo, not a design system)

The API calls go through a proxy in development, hitting our FastAPI backend directly in production.

## Project Structure

```
part-3/
├── src/
│   ├── main.jsx     # React entry point
│   ├── App.jsx      # Main component
│   └── index.css    # Styles
├── index.html
├── package.json
├── vite.config.js
├── Dockerfile
└── nginx.conf
```

## The Main Component

Here's the core of `App.jsx`:

```jsx
import { useState, useEffect } from 'react'

const API_URL = import.meta.env.VITE_API_URL || '/api'

function App() {
  const [stats, setStats] = useState({ n_users: 0, n_items: 0 })
  const [userId, setUserId] = useState('')
  const [itemId, setItemId] = useState('')
  const [userRecommendations, setUserRecommendations] = useState([])
  const [similarItems, setSimilarItems] = useState([])
  const [userLoading, setUserLoading] = useState(false)
  const [itemLoading, setItemLoading] = useState(false)
  const [userError, setUserError] = useState('')
  const [itemError, setItemError] = useState('')

  // Fetch stats on mount
  useEffect(() => {
    fetch(`${API_URL}/stats`)
      .then((res) => res.json())
      .then((data) => setStats(data))
      .catch((err) => console.error('Failed to fetch stats:', err))
  }, [])

  // ... rest of the component
}
```

The component maintains state for both panels independently. Loading states and errors are tracked separately so one panel doesn't block the other.

## Fetching Recommendations

The fetch functions are straightforward:

```jsx
const fetchUserRecommendations = async () => {
  if (!userId.trim()) return

  setUserLoading(true)
  setUserError('')
  setUserRecommendations([])

  try {
    const res = await fetch(
      `${API_URL}/recommendations/user/${encodeURIComponent(userId)}?limit=10`
    )

    if (!res.ok) {
      if (res.status === 404) {
        throw new Error('User not found')
      }
      throw new Error('Failed to fetch recommendations')
    }

    const data = await res.json()
    setUserRecommendations(data.recommendations)
  } catch (err) {
    setUserError(err.message)
  } finally {
    setUserLoading(false)
  }
}
```

The `encodeURIComponent` is important — user IDs might contain special characters. The error handling distinguishes between "user not found" (404) and other failures.

## The Click-to-Explore Pattern

This is the interaction I wanted most: click any recommended item and immediately see what's similar to it:

```jsx
const handleItemClick = (itemId) => {
  fetchSimilarItems(itemId)
}

// In the render:
<div
  className="recommendation-item"
  onClick={() => handleItemClick(item.item_id)}
>
  ...
</div>
```

It makes exploring the embedding space feel natural. "This item was recommended... what else is like it?" Click. "Oh interesting, these are all in the same category." That kind of discovery loop.

## Visualizing Scores

The scores are relative — what matters is how items compare to each other, not the absolute values. I normalize them to the maximum score in each list:

```jsx
const getScorePercentage = (score, items) => {
  if (items.length === 0) return 0
  const maxScore = Math.max(...items.map((i) => i.score))
  return (score / maxScore) * 100
}
```

Then render as a progress bar:

```jsx
<div className="score-bar">
  <div
    className="fill"
    style={{
      width: `${getScorePercentage(item.score, userRecommendations)}%`,
    }}
  />
</div>
```

The top recommendation always gets a full bar. Others show how they compare. It's a small touch, but it makes the recommendations feel more tangible.

## Styling

The CSS is minimal but functional. A few highlights:

```css
.recommendation-item {
  display: flex;
  align-items: center;
  padding: 0.75rem;
  background: #f8f9fa;
  border-radius: 8px;
  cursor: pointer;
  transition: background-color 0.2s;
}

.recommendation-item:hover {
  background: #e5e7eb;
}

.recommendation-item .rank {
  width: 2rem;
  height: 2rem;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #2563eb;
  color: white;
  border-radius: 50%;
  font-size: 0.875rem;
  font-weight: 600;
  margin-right: 1rem;
}
```

Each item shows its rank in a blue circle, the item ID, a score bar, and the raw score value. The hover effect hints that items are clickable.

## Docker and Nginx

For production, I'm using a multi-stage Docker build:

```dockerfile
# Build stage
FROM node:20-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

# Production stage
FROM nginx:alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 3000
CMD ["nginx", "-g", "daemon off;"]
```

The nginx config proxies API requests to the backend:

```nginx
server {
    listen 3000;
    root /usr/share/nginx/html;
    index index.html;

    location / {
        try_files $uri $uri/ /index.html;
    }

    location /api/ {
        proxy_pass http://api:8000/;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
    }
}
```

## The Full Stack

With all three parts, the docker-compose at the project root brings up everything:

```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16
    # ... config

  api:
    build: ./part-2
    depends_on:
      postgres:
        condition: service_healthy

  frontend:
    build: ./part-3
    ports:
      - "3000:3000"
    depends_on:
      - api
```

Start it all with:

```sh
docker-compose up -d
```

Then open http://localhost:3000 and start exploring.

## The Journey So Far

Let me take a step back. We started with a question: *what if we stored embeddings like regular data?*

Three articles later, we have:
1. A Metaflow pipeline that trains ALS and stores embeddings in pgvector
2. A FastAPI service that queries those embeddings with simple SQL
3. A React frontend that makes recommendations tangible

The whole thing runs in Docker. No special ML infrastructure. No model servers. Just a database and some API calls.

The beauty of this approach is that recommendations become a database problem. Need to filter by category? Add a JOIN. Need to exclude out-of-stock items? Add a WHERE clause. Need to boost recent products? Add a scoring factor. It's all SQL.

## Ideas for What's Next

If you're building on this:
- **Add product metadata**: Show names, images, and prices instead of just IDs
- **Track interactions**: Log clicks and views, then retrain periodically
- **A/B testing**: Serve different embedding versions and compare engagement
- **Hybrid recommendations**: Combine collaborative filtering with content-based (product descriptions as embeddings)
- **Real-time updates**: Use PostgreSQL LISTEN/NOTIFY for instant UI updates

## Try It Yourself

The complete code is on GitHub. To run everything:

```sh
# Clone the repo
git clone https://github.com/yourusername/vectordb-recommender
cd vectordb-recommender

# Start the stack
docker-compose up -d

# Generate data and train (first time only)
cd part-1
pip install -e .
python scripts/download_data.py
python src/flow.py run
cd ..

# Open the frontend
open http://localhost:3000
```

Enter `user_0` through `user_9999` to see recommendations. Click any item to find similar products.

This has been quite a journey — from matrix factorization to vector databases to a working demo. If you build something with it, I'd love to hear about it.
