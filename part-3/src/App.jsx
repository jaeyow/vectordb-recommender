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

  const fetchSimilarItems = async (id = itemId) => {
    if (!id.trim()) return

    setItemLoading(true)
    setItemError('')
    setSimilarItems([])
    setItemId(id)

    try {
      const res = await fetch(
        `${API_URL}/recommendations/item/${encodeURIComponent(id)}?limit=10`
      )

      if (!res.ok) {
        if (res.status === 404) {
          throw new Error('Item not found')
        }
        throw new Error('Failed to fetch similar items')
      }

      const data = await res.json()
      setSimilarItems(data.similar_items)
    } catch (err) {
      setItemError(err.message)
    } finally {
      setItemLoading(false)
    }
  }

  const handleItemClick = (itemId) => {
    fetchSimilarItems(itemId)
  }

  const getScorePercentage = (score, items) => {
    if (items.length === 0) return 0
    const maxScore = Math.max(...items.map((i) => i.score))
    return (score / maxScore) * 100
  }

  return (
    <div className="container">
      <header>
        <h1>VectorDB Recommender</h1>
        <p>Collaborative filtering with pgvector</p>
      </header>

      <div className="stats">
        <div className="stat-card">
          <div className="value">{stats.n_users.toLocaleString()}</div>
          <div className="label">Users</div>
        </div>
        <div className="stat-card">
          <div className="value">{stats.n_items.toLocaleString()}</div>
          <div className="label">Items</div>
        </div>
      </div>

      <div className="main-content">
        {/* User Recommendations Panel */}
        <div className="panel">
          <div className="panel-header">
            <h2>User Recommendations</h2>
          </div>
          <div className="panel-content">
            <div className="input-group">
              <input
                type="text"
                placeholder="Enter user ID (e.g., user_123)"
                value={userId}
                onChange={(e) => setUserId(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && fetchUserRecommendations()}
              />
              <button onClick={fetchUserRecommendations} disabled={userLoading}>
                {userLoading ? 'Loading...' : 'Get'}
              </button>
            </div>

            {userError && <div className="error">{userError}</div>}

            {userRecommendations.length > 0 ? (
              <div className="recommendations-list">
                {userRecommendations.map((item, index) => (
                  <div
                    key={item.item_id}
                    className="recommendation-item"
                    onClick={() => handleItemClick(item.item_id)}
                  >
                    <div className="rank">{index + 1}</div>
                    <div className="details">
                      <div className="item-id">{item.item_id}</div>
                      <div className="score-bar">
                        <div
                          className="fill"
                          style={{
                            width: `${getScorePercentage(item.score, userRecommendations)}%`,
                          }}
                        />
                      </div>
                    </div>
                    <div className="score-value">{item.score.toFixed(4)}</div>
                  </div>
                ))}
              </div>
            ) : (
              !userLoading &&
              !userError && (
                <div className="empty-state">
                  Enter a user ID to see personalized recommendations
                </div>
              )
            )}
          </div>
        </div>

        {/* Similar Items Panel */}
        <div className="panel">
          <div className="panel-header">
            <h2>Similar Items</h2>
          </div>
          <div className="panel-content">
            <div className="input-group">
              <input
                type="text"
                placeholder="Enter item ID (e.g., product_42)"
                value={itemId}
                onChange={(e) => setItemId(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && fetchSimilarItems()}
              />
              <button onClick={() => fetchSimilarItems()} disabled={itemLoading}>
                {itemLoading ? 'Loading...' : 'Find'}
              </button>
            </div>

            {itemError && <div className="error">{itemError}</div>}

            {similarItems.length > 0 ? (
              <div className="recommendations-list">
                {similarItems.map((item, index) => (
                  <div
                    key={item.item_id}
                    className="recommendation-item"
                    onClick={() => handleItemClick(item.item_id)}
                  >
                    <div className="rank">{index + 1}</div>
                    <div className="details">
                      <div className="item-id">{item.item_id}</div>
                      <div className="score-bar">
                        <div
                          className="fill"
                          style={{
                            width: `${getScorePercentage(item.score, similarItems)}%`,
                          }}
                        />
                      </div>
                    </div>
                    <div className="score-value">{item.score.toFixed(4)}</div>
                  </div>
                ))}
              </div>
            ) : (
              !itemLoading &&
              !itemError && (
                <div className="empty-state">
                  Enter an item ID or click a recommendation to find similar items
                </div>
              )
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

export default App
