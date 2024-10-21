#include <Map.h>
#include <Frame.h>
#include <KeyFrame.h>
#include <MapPoint.h>
#include <KeyFrameDB.h>
#include <User.h>
#include <windows.h>

namespace EdgeSLAM {
	std::atomic<long unsigned int> Map::mnNextMapID = 0;
	std::atomic<long unsigned int> Map::mnNextMapPointID = 0;
	std::atomic<long unsigned int> Map::mnNextKeyFrameID = 0;

	Map::Map(KeyFrameDB* pDB, DBoW3::Vocabulary* voc, bool bFixScale)
		//Map::Map(DBoW3::Vocabulary* voc, bool bFixScale)
		:mnMaxKFid(0), mnBigChangeIdx(0), mnNumMappingFrames(0), mnNumLoopClosingFrames(0), mnNumPlaneEstimation(0), 
		mState(MapState::NoImages), mLCState(LoopClosingState::idle), mpVoc(voc),
		mbResetRequested(false), mbFinishRequested(false), mbFinished(false),
		mbAbortBA(false), mbStopped(false), mbStopRequested(false), mbNotStop(false),
		mpMatchedKF(nullptr), mnLastLoopKFid(0), mbRunningGBA(false), mbFinishedGBA(true),
		mbStopGBA(false), mpThreadGBA(nullptr), mbFixScale(bFixScale), mnFullBAIdx(0), mbVisualized(false), mpKeyFrameDB(pDB),
		mIsInUse(false), mbBad(false), mnInitKFid(0), mnId(mnNextMapID++), mnLastKeyFrameID(-1),
		mnMapChange(0), mnMapChangeNotified(0), mpFirstRegionKF(nullptr), mpKFinitial(nullptr),
		mnLoopNumCoincidences(0), mnLoopNumNotFound(0), mpLoopLastCurrentKF(nullptr), mpLoopMatchedKF(nullptr)
	{
		//mpKeyFrameDB = new KeyFrameDB(voc);
		//mObjectTest.Update(cv::Mat::zeros(0, 4, CV_32FC1));
		//mvvPlanarMPs = std::vector<std::vector<cv::Mat>>(3);
	}

	Map::Map(KeyFrameDB* pDB, DBoW3::Vocabulary* voc, unsigned long int initKFid, bool bFixScale)
		:mnMaxKFid(initKFid), mnBigChangeIdx(0), mnNumMappingFrames(0), mnNumLoopClosingFrames(0), mnNumPlaneEstimation(0), 
		mState(MapState::NoImages), mLCState(LoopClosingState::idle), mpVoc(voc),
		mbResetRequested(false), mbFinishRequested(false), mbFinished(false),
		mbAbortBA(false), mbStopped(false), mbStopRequested(false), mbNotStop(false),
		mpMatchedKF(nullptr), mnLastLoopKFid(0), mbRunningGBA(false), mbFinishedGBA(true),
		mbStopGBA(false), mpThreadGBA(nullptr), mbFixScale(bFixScale), mnFullBAIdx(0), mbVisualized(false), mpKeyFrameDB(pDB),
		mIsInUse(false), mbBad(false), mnInitKFid(initKFid), mnId(mnNextMapID++), mnLastKeyFrameID(-1),
		mnMapChange(0), mnMapChangeNotified(0), mpFirstRegionKF(nullptr), mpKFinitial(nullptr),
		mnLoopNumCoincidences(0), mnLoopNumNotFound(0), mpLoopLastCurrentKF(nullptr), mpLoopMatchedKF(nullptr)
	{}

	/*Map::Map(ORBVocabulary* voc) : mnNumMappingFrames(0), mnNextKeyFrameID(0), mnNextMapPointID(0), mState(MapState::NoImages) {
		mpKeyFrameDB = new KeyFrameDB(voc);
	}*/
	Map::~Map() {

	}

	long unsigned int Map::MapPointsInMap(){
		return mspMapPoints.Size();
	}
	long unsigned int Map::KeyFramesInMap(){
		return mmpKeyFrames.Size();
	}
	
	MapState Map::GetState() {
		std::unique_lock<std::mutex> lock(mMutexState);
		return mState;
	}
	
	void Map::SetState(MapState stat) {
		std::unique_lock<std::mutex> lock(mMutexState);
		mState = stat;
	}
	
	//리셋 조건 : 맵에 접속 1 && 키프레임수 5 이하일 때 트래킹 실패하면
	void Map::Reset() {
		auto devices = mSetConnectedDevices.Get();
		for (auto d : devices) {
			d->mbRequestedReset = true;
		}

		/*auto mmpKFs = mmpKeyFrames.Get();
		for (auto pair : mmpKFs) {
			auto pKF = pair.second;
			pKF->UpdateMap(nullptr);
		}*/

		mspMapPoints.Clear();
		mmpKeyFrames.Clear();
		mnMaxKFid = mnInitKFid.load();
		mnLastKeyFrameID = -1;
		mvpKeyFrameOrigins.clear();
		mlpNewMPs.clear();
		mState = MapState::NoImages;

		//기기 리셋 필요함.
	}
	void Map::clear()
	{
		auto mmpKFs = mmpKeyFrames.Get();
		for (auto pair : mmpKFs) {
			auto pKF = pair.second;
			pKF->UpdateMap(nullptr);
		}

		mspMapPoints.Clear();
		mmpKeyFrames.Clear();
		mnMaxKFid = mnInitKFid.load();
		mnLastKeyFrameID = -1;
	}

	void Map::AddDevice(User* _user){
		if (!mSetConnectedDevices.Count(_user))
			mSetConnectedDevices.Update(_user);
	}
	void Map::RemoveDevice(User* _user){
		if (mSetConnectedDevices.Count(_user))
			mSetConnectedDevices.Erase(_user);
	}

	void Map::AddMapPoint(MapPoint* pMP){
		if (!mspMapPoints.Count(pMP))
			mspMapPoints.Update(pMP);
	}
	void Map::RemoveMapPoint(MapPoint* pMP){
		if (mspMapPoints.Count(pMP))
			mspMapPoints.Erase(pMP);
	}
	std::vector<MapPoint*> Map::GetAllMapPoints(){
		return mspMapPoints.ConvertVector();
	}
	int Map::GetNumMapPoints(){
		return mspMapPoints.Size();
	}

	void Map::AddKeyFrame(KeyFrame* pF){
		int id = pF->mnId;
		if (mmpKeyFrames.Size() == 0){
			mpKFinitial = pF;
			mnInitKFid = id;
		}
		if (!mmpKeyFrames.Count(id)) {
			mmpKeyFrames.Update(id, pF);
		}
		if (pF->mnId > mnMaxKFid)
			mnMaxKFid = pF->mnId;
	}
	
	KeyFrame* Map::GetKeyFrame(int id) {
		if (mmpKeyFrames.Count(id))
			return mmpKeyFrames.Get(id);
		return nullptr;
	}
	void Map::RemoveKeyFrame(KeyFrame* pF){
		int id = pF->mnId;
		if (mmpKeyFrames.Count(id))
			mmpKeyFrames.Erase(id);
	}
	std::vector<KeyFrame*> Map::GetAllKeyFrames(){
		auto mapKFs = mmpKeyFrames.Get();
		std::vector<KeyFrame*> res;
		for (auto pair : mapKFs) {
			auto pKF = pair.second;
			res.push_back(pKF);
		}
		return std::vector<KeyFrame*>(res.begin(), res.end());
	}
	int Map::GetNumKeyFrames(){
		return mmpKeyFrames.Size();
	}
	void Map::Delete(){
		//{
		//	{
		//		std::unique_lock<std::mutex> lock(mMutexMPs);
		//		for (auto iter = mspMapPoints.begin(), iend = mspMapPoints.end(); iter != iend; iter++) {
		//			delete *iter;
		//		}
		//	}
		//	{
		//		////이 안에서 에러 있음.
		//		std::unique_lock<std::mutex> lock(mMutexKFs);
		//		for (auto iter = mmpKeyFrames.begin(), iend = mmpKeyFrames.end(); iter != iend; iter++)
		//		{
		//			auto pKF = iter->second;
		//			pKF->reset_map_points();
		//			delete pKF;
		//		}
		//	}
		//	
		//	mspMapPoints.clear();
		//	mmpKeyFrames.clear();

		//	mvpKeyFrameOrigins.clear();
		//	mnNextKeyFrameID = 0;
		//	mnNextMapPointID = 0;
		//	mlpNewMPs.clear();
		//	mState = MapState::NoImages;
		//	
		//	//add variable
		//}
	}

	void Map::InformNewBigChange()
	{
		mnBigChangeIdx++;
	}

	int Map::GetLastBigChangeIdx()
	{
		return mnBigChangeIdx.load();
	}

	long unsigned int Map::GetId()
	{
		return mnId;
	}
	long unsigned int Map::GetInitKFid()
	{
		return mnInitKFid;
	}

	void Map::SetInitKFid(long unsigned int initKFif)
	{
		mnInitKFid = initKFif;
	}

	long unsigned int Map::GetMaxKFid()
	{
		return mnMaxKFid;
	}

	KeyFrame* Map::GetOriginKF()
	{
		return mpKFinitial;
	}

	void Map::SetCurrentMap()
	{
		mIsInUse = true;
	}

	void Map::SetStoredMap()
	{
		mIsInUse = false;
	}
	bool Map::IsInUse()
	{
		return mIsInUse;
	}

	void Map::SetBad()
	{
		mbBad = true;
	}

	bool Map::IsBad()
	{
		return mbBad;
	}

	

	//////////////Thread sync
	void Map::RequestStop()
	{
		mbStopRequested = true;
		mbAbortBA = true;
	}
	bool Map::Stop()
	{
		if (mbStopRequested && !mbNotStop)
		{ 
			mbStopped = true;
			return true;
		}
		return false;
	}
	bool Map::isStopped()
	{
		return mbStopped;
	}
	bool Map::stopRequested()
	{
		return mbStopRequested.load();
	}
	bool Map::SetNotStop(bool flag)
	{

		if (flag && mbStopped)
			return false;
		mbNotStop = flag;
		return true;
	}
	void Map::Release()
	{
		if (mbFinished)
			return;
		mbStopped = false;
		mbStopRequested = false;
		/*for (std::list<KeyFrame*>::iterator lit = mlNewKeyFrames.begin(), lend = mlNewKeyFrames.end(); lit != lend; lit++)
		delete *lit;
		mlNewKeyFrames.clear();*/
	}
	void Map::RequestReset()
	{
		{
			mbResetRequested = true;
		}

		while (1)
		{
			{
				if (!mbResetRequested)
					break;
			}
			Sleep(3000);
		}
	}

	void Map::ResetIfRequested()
	{
		if (mbResetRequested)
		{
			//mlNewKeyFrames.clear();
			//mlpRecentAddedMapPoints.clear();
			mbResetRequested = false;
		}
	}

	void Map::RequestFinish()
	{
		mbFinishRequested = true;
	}

	bool Map::CheckFinish()
	{
		return mbFinishRequested.load();
	}

	void Map::SetFinish()
	{
		mbFinished = true;
		mbStopped = true;
	}

	bool Map::isFinished()
	{
		return mbFinished.load();
	}

	bool Map::isRunningGBA(){
		return mbRunningGBA.load();
	}
	bool Map::isFinishedGBA(){
		return mbFinishedGBA.load();
	}

	//////////////Thread sync

	////V3
	void Map::ChangeId(long unsigned int nId)
	{
		mnId = nId;
	}

	int Map::GetMapChangeIndex(){
		return mnMapChange;
	}
	void Map::IncreaseChangeIndex(){
		mnMapChange++;
	}
	int Map::GetLastMapChange(){
		return mnMapChangeNotified;
	}
	void Map::SetLastMapChange(int currentChangeId){
		mnMapChangeNotified = currentChangeId;
	}
	////V3

	////////////////Local Map
	LocalMap::LocalMap(){}
	LocalMap::~LocalMap(){
		for (int i = 0; i < mvpLocalTPs.size(); i++)
			delete mvpLocalTPs[i];
		std::vector<MapPoint*>().swap(mvpLocalMPs);
		std::vector<KeyFrame*>().swap(mvpLocalKFs);
		std::vector<TrackPoint*>().swap(mvpLocalTPs);
		std::set<KeyFrame*>().swap(mspLocalKFs);
	}
	LocalCovisibilityMap::LocalCovisibilityMap() :LocalMap()
	{}
	LocalCovisibilityMap::~LocalCovisibilityMap() {	}
	/////////////keyframe
	void LocalCovisibilityMap::UpdateLocalMap(KeyFrame* kf, std::vector<KeyFrame*>& vpLocalKFs, std::vector<MapPoint*>& vpLocalMPs){
		UpdateLocalKeyFrames(kf, vpLocalKFs);
		UpdateLocalMapPoitns(kf, vpLocalKFs, vpLocalMPs);
	}
	void LocalCovisibilityMap::UpdateLocalKeyFrames(KeyFrame* kf, std::vector<KeyFrame*>& vpLocalKFs){
		// Each map point vote for the keyframes in which it has been observed
		std::map<KeyFrame*, int> keyframeCounter;
		int nFrameID = kf->mnId;
		for (int i = 0; i<kf->N; i++)
		{
			auto pMP = kf->mvpMapPoints.get(i);
			if (pMP && !pMP->isBad()) {
				const std::map<KeyFrame*, size_t> observations = pMP->GetObservations();
				for (std::map<KeyFrame*, size_t>::const_iterator it = observations.begin(), itend = observations.end(); it != itend; it++)
					keyframeCounter[it->first]++;
			}
			else {
				kf->mvpMapPoints.update(i,nullptr);
			}
		}

		if (keyframeCounter.empty())
			return;

		int max = 0;
		KeyFrame* pKFmax = static_cast<KeyFrame*>(nullptr);

		// All keyframes that observe a map point are included in the local map. Also check which keyframe shares most points
		for (std::map<KeyFrame*, int>::const_iterator it = keyframeCounter.begin(), itEnd = keyframeCounter.end(); it != itEnd; it++)
		{
			KeyFrame* pKF = it->first;

			if (pKF->isBad())
				continue;

			if (it->second>max)
			{
				max = it->second;
				pKFmax = pKF;
			}

			vpLocalKFs.push_back(it->first);
			mspLocalKFs.insert(pKF);
		}

		// Include also some not-already-included keyframes that are neighbors to already-included keyframes
		//for (std::vector<KeyFrame*>::const_iterator itKF = vpLocalKFs.begin(), itEndKF = vpLocalKFs.end(); itKF != itEndKF; itKF++)
		for (size_t i = 0, iend = vpLocalKFs.size(); i < iend; i++)
		{
			// Limit the number of keyframes
			if (vpLocalKFs.size()>80)
				break;

			KeyFrame* pKF = vpLocalKFs[i];// *itKF;

			const std::vector<KeyFrame*> vNeighs = pKF->GetBestCovisibilityKeyFrames(10);

			for (std::vector<KeyFrame*>::const_iterator itNeighKF = vNeighs.begin(), itEndNeighKF = vNeighs.end(); itNeighKF != itEndNeighKF; itNeighKF++)
			{
				KeyFrame* pNeighKF = *itNeighKF;
				if (pNeighKF && !pNeighKF->isBad() && !mspLocalKFs.count(pNeighKF))
				{
					mspLocalKFs.insert(pNeighKF);
					break;
				}
			}

			const std::set<KeyFrame*> spChilds = pKF->GetChilds();
			for (std::set<KeyFrame*>::const_iterator sit = spChilds.begin(), send = spChilds.end(); sit != send; sit++)
			{
				KeyFrame* pChildKF = *sit;
				if (pChildKF && !pChildKF->isBad() && !mspLocalKFs.count(pChildKF))
				{
					mspLocalKFs.insert(pChildKF);
					break;
				}
			}

			KeyFrame* pParent = pKF->GetParent();
			if (pParent && !pParent->isBad() && !mspLocalKFs.count(pParent))
			{
				mspLocalKFs.insert(pParent);
				break;
			}

		}

	}
	void LocalCovisibilityMap::UpdateLocalMapPoitns(KeyFrame* kf, std::vector<KeyFrame*>& vpLocalKFs, std::vector<MapPoint*>& vpLocalMPs){
		std::set<MapPoint*> spMPs;
		for (std::vector<KeyFrame*>::const_iterator itKF = vpLocalKFs.begin(), itEndKF = vpLocalKFs.end(); itKF != itEndKF; itKF++)
		{
			KeyFrame* pKF = *itKF;
			const std::vector<MapPoint*> vpMPs = pKF->GetMapPointMatches();

			for (std::vector<MapPoint*>::const_iterator itMP = vpMPs.begin(), itEndMP = vpMPs.end(); itMP != itEndMP; itMP++)
			{
				MapPoint* pMP = *itMP;
				if (!pMP || pMP->isBad() || spMPs.count(pMP))
					continue;
				vpLocalMPs.push_back(pMP);
				spMPs.insert(pMP);
			}
		}
	}
	////////////keyframe

	void LocalCovisibilityMap::UpdateLocalMap(User* user, Frame* f) {
		UpdateLocalKeyFrames(user, f, mvpLocalKFs);
		UpdateLocalMapPoitns(f, mvpLocalKFs, mvpLocalMPs, mvpLocalTPs);
		//std::cout << "local map = " << mvpLocalKFs.size() << " " << mvpLocalMPs.size() << std::endl;
	}
	void LocalCovisibilityMap::UpdateLocalKeyFrames(User* user, Frame* f, std::vector<KeyFrame*>& vpLocalKFs) {
		// Each map point vote for the keyframes in which it has been observed
		std::map<KeyFrame*, int> keyframeCounter;
		int nFrameID = f->mnFrameID;
		for (int i = 0; i<f->N; i++)
		{
			auto pMP = f->mvpMapPoints[i];
			if (pMP && !pMP->isBad()) {
				const std::map<KeyFrame*, size_t> observations = pMP->GetObservations();
				for (std::map<KeyFrame*, size_t>::const_iterator it = observations.begin(), itend = observations.end(); it != itend; it++)
					keyframeCounter[it->first]++;
			}
			else {
				f->mvpMapPoints[i] = nullptr;
			}
		}
		
		if (keyframeCounter.empty())
			return;

		int max = 0;
		KeyFrame* pKFmax = static_cast<KeyFrame*>(nullptr);

		// All keyframes that observe a map point are included in the local map. Also check which keyframe shares most points
		for (std::map<KeyFrame*, int>::const_iterator it = keyframeCounter.begin(), itEnd = keyframeCounter.end(); it != itEnd; it++)
		{
			KeyFrame* pKF = it->first;

			if (pKF->isBad())
				continue;

			if (it->second>max)
			{
				max = it->second;
				pKFmax = pKF;
			}

			vpLocalKFs.push_back(it->first);
			mspLocalKFs.insert(pKF);
		}

		// Include also some not-already-included keyframes that are neighbors to already-included keyframes
		//for (std::vector<KeyFrame*>::const_iterator itKF = vpLocalKFs.begin(), itEndKF = vpLocalKFs.end(); itKF != itEndKF; itKF++)
		for(size_t i =0, iend = vpLocalKFs.size(); i < iend; i++)
		{
			// Limit the number of keyframes
			if (vpLocalKFs.size()>80)
				break;

			KeyFrame* pKF = vpLocalKFs[i];// *itKF;

			const std::vector<KeyFrame*> vNeighs = pKF->GetBestCovisibilityKeyFrames(10);

			for (std::vector<KeyFrame*>::const_iterator itNeighKF = vNeighs.begin(), itEndNeighKF = vNeighs.end(); itNeighKF != itEndNeighKF; itNeighKF++)
			{
				KeyFrame* pNeighKF = *itNeighKF;
				if (pNeighKF && !pNeighKF->isBad() && !mspLocalKFs.count(pNeighKF))
				{
					mspLocalKFs.insert(pNeighKF);
					break;
					/*if (pNeighKF->mnTrackReferenceForFrame != nFrameID)
					{
						vpLocalKFs.push_back(pNeighKF);
						pNeighKF->mnTrackReferenceForFrame = nFrameID;
						break;
					}*/
				}
			}

			const std::set<KeyFrame*> spChilds = pKF->GetChilds();
			for (std::set<KeyFrame*>::const_iterator sit = spChilds.begin(), send = spChilds.end(); sit != send; sit++)
			{
				KeyFrame* pChildKF = *sit;
				if (pChildKF && !pChildKF->isBad() && !mspLocalKFs.count(pChildKF))
				{
					mspLocalKFs.insert(pChildKF);
					break;
					/*if (pChildKF->mnTrackReferenceForFrame != nFrameID)
					{
						vpLocalKFs.push_back(pChildKF);
						pChildKF->mnTrackReferenceForFrame = nFrameID;
						break;
					}*/
				}
			}

			KeyFrame* pParent = pKF->GetParent();
			if (pParent && !pParent->isBad() && !mspLocalKFs.count(pParent))
			{
				mspLocalKFs.insert(pParent);
				break;
				/*if (pParent->mnTrackReferenceForFrame != nFrameID)
				{
					vpLocalKFs.push_back(pParent);
					pParent->mnTrackReferenceForFrame = nFrameID;
					break;
				}*/
			}

		}
		if (pKFmax && !pKFmax->isBad())
		{
			user->mpRefKF = pKFmax;
		}
	}
	void LocalCovisibilityMap::UpdateLocalMapPoitns(Frame* f, std::vector<KeyFrame*>& vpLocalKFs, std::vector<MapPoint*>& vpLocalMPs, std::vector<TrackPoint*>& vpLocalTPs){
		std::set<MapPoint*> spMPs;
		for (std::vector<KeyFrame*>::const_iterator itKF = vpLocalKFs.begin(), itEndKF = vpLocalKFs.end(); itKF != itEndKF; itKF++)
		{
			if (spMPs.size() >= 4000)
				break;
			KeyFrame* pKF = *itKF;
			const std::vector<MapPoint*> vpMPs = pKF->GetMapPointMatches();

			for (std::vector<MapPoint*>::const_iterator itMP = vpMPs.begin(), itEndMP = vpMPs.end(); itMP != itEndMP; itMP++)
			{
				MapPoint* pMP = *itMP;
				if (!pMP || pMP->isBad() || spMPs.count(pMP))
					continue;
				vpLocalMPs.push_back(pMP);
				vpLocalTPs.push_back(new TrackPoint());
				spMPs.insert(pMP);
				//pMP->mnTrackReferenceForFrame = f->mnFrameID;
			}
		}
	}
}