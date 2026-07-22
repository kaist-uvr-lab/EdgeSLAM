#include <LoopCloserV3.h>
#include <LoopCloser.h>
#include <SLAM.h>
#include <MapManager.h>
#include <Map.h>
#include <User.h>
#include <Camera.h>
#include <KeyFrame.h>
#include <MapPoint.h> 
#include <KeyFrameDB.h>
#include <SearchPoints.h>
#include <Optimizer.h>
#include <Converter.h>
#include <DataConverter.h>
#include <Sim3Solver.h>

#include <Optimize/se3quat.h>
#include <Optimize/Sim3.h>
#include <windows.h>

namespace EdgeSLAM {
    LoopCloserV3::LoopCloserV3()
    :mnMergeNumNotFound(0), mnMergeNumCoincidences(0)
    {}
    LoopCloserV3::~LoopCloserV3(){}
	void LoopCloserV3::ProcessLoopClosing(SLAM* system, Map* map, KeyFrame* kf) {
		auto pLoopCloser = system->mpLoopCloserV3;
		auto pKeyFrameDB = system->mpKeyFrameDB;
		if (kf->mnId < 2)
			return;
		if (map->mnNumLoopClosingFrames == 1) {
			return;
		}
		map->mnNumLoopClosingFrames++;

		//마지막 키프레임 하는것
		//무시
		//나중에 필요하면 복원 
		bool bMergeDetected = false;
        bool bLoopDetected = false;
		bool bFindedRegion = pLoopCloser->NewDetectCommonRegions(kf, pKeyFrameDB, bMergeDetected, bLoopDetected);

        //std::cout << "LoopV3Test = " <<map->mnId<<"=="<< bMergeDetected << " " << bLoopDetected << " == " << map->GetAllKeyFrames().size() << std::endl;

		if (bFindedRegion) {
			if (bMergeDetected) {
                BaseSLAM::Optimization::SE3Quat mTmw(CommonUtils::DataConverter::toSE3Quat(pLoopCloser->mpMergeMatchedKF->GetPose()));
				BaseSLAM::Optimization::Sim3 gSmw2(mTmw.GetRotation(), mTmw.GetTranslation(), 1.0);
                BaseSLAM::Optimization::SE3Quat mTcw(CommonUtils::DataConverter::toSE3Quat(kf->GetPose()));
                BaseSLAM::Optimization::Sim3 gScw1(mTcw.GetRotation(), mTcw.GetTranslation(), 1.0);
                BaseSLAM::Optimization::Sim3 gSw2c = pLoopCloser->mg2oMergeSlw.inverse();
                BaseSLAM::Optimization::Sim3 gSw1m = pLoopCloser->mg2oMergeSlw;

                pLoopCloser->mSold_new = (gSw2c * gScw1);
                pLoopCloser->mg2oMergeSmw = gSmw2 * gSw2c * gScw1;

                pLoopCloser->mg2oMergeScw = pLoopCloser->mg2oMergeSlw;
				pLoopCloser->MergeLocal(system, system->mpMapManager, kf);
                				
				// Reset all variables
                pLoopCloser->mpMergeLastCurrentKF->SetErase();
                pLoopCloser->mpMergeMatchedKF->SetErase();
                pLoopCloser->mnMergeNumCoincidences = 0;
                pLoopCloser->mvpMergeMatchedMPs.clear();
                pLoopCloser->mvpMergeMPs.clear();
                pLoopCloser->mnMergeNumNotFound = 0;

				if (bLoopDetected)
				{
					// Reset Loop variables
                    map->mpLoopLastCurrentKF->SetErase();
                    map->mpLoopMatchedKF->SetErase();
                    map->mnLoopNumCoincidences = 0;
                    map->mvpLoopMatchedMPs.clear();
                    map->mvpLoopMPs.clear();
                    map->mnLoopNumNotFound = 0;
                    bLoopDetected = false;
				}

			}
			if (bLoopDetected)
			{
				bool bGoodLoop = true;
				
				map->mg2oLoopScw = map->mg2oLoopSlw;
				
				if (bGoodLoop) {
					map->mvpLoopMapPoints = map->mvpLoopMPs;
					pLoopCloser->CorrectLoop(system, map, kf);
                    //map->mnNumCorrection += 1;
				}

				// Reset all variables
                map->mpLoopLastCurrentKF->SetErase();
                map->mpLoopMatchedKF->SetErase();
                map->mnLoopNumCoincidences = 0;
                map->mvpLoopMatchedMPs.clear();
                map->mvpLoopMPs.clear();
                map->mnLoopNumNotFound = 0;
			}
		}

		map->mnNumLoopClosingFrames--;
	}

	bool LoopCloserV3::NewDetectCommonRegions(KeyFrame* kf, KeyFrameDB* pKeyFrameDB, bool& bMergeDetected, bool& bLoopDetected) {

		//순환되는건데 처리 필요함.
		auto pLastMap = kf->GetMap();

		kf->SetNotErase();
		kf->mbCurrentPlaceRecognition = true;

		if (pLastMap->GetAllKeyFrames().size() < 12)
		{
			// cout << "LoopClousure: Stereo KF inserted without check, map is small: " << mpCurrentKF->mnId << endl;
			pKeyFrameDB->add(kf);
			kf->SetErase();
			return false;
		}

		bool bLoopDetectedInKF = false;
		bool bCheckSpatial = false;
		
		if (pLastMap->mnLoopNumCoincidences > 0)
		{
            std::cout << "LoopV3::LoopCoincidences::start" << std::endl;
			bCheckSpatial = true;
			// Find from the last KF candidates
			BaseSLAM::Optimization::SE3Quat mTcl = CommonUtils::DataConverter::toSE3Quat(kf->GetPose() * kf->GetPoseInverse());;
			BaseSLAM::Optimization::Sim3 gScl(mTcl.GetRotation(), mTcl.GetTranslation(), 1.0);
			BaseSLAM::Optimization::Sim3 gScw = gScl * pLastMap->mg2oLoopSlw;
			int numProjMatches = 0;
			std::vector<MapPoint*> vpMatchedMPs;
			bool bCommonRegion = DetectAndReffineSim3FromLastKF(kf, pLastMap->mpLoopMatchedKF, gScw, numProjMatches, pLastMap->mvpLoopMPs, vpMatchedMPs);
			if (bCommonRegion)
			{
				bLoopDetectedInKF = true;

                pLastMap->mnLoopNumCoincidences++;
                pLastMap->mpLoopLastCurrentKF->SetErase();
                pLastMap->mpLoopLastCurrentKF = kf;
                pLastMap->mg2oLoopSlw = gScw;
                pLastMap->mvpLoopMatchedMPs = vpMatchedMPs;

				bLoopDetected = pLastMap->mnLoopNumCoincidences >= 3;
                pLastMap->mnLoopNumNotFound = 0;

				if (!bLoopDetected)
				{
					std::cout << "PR: Loop detected with Reffine Sim3" << std::endl;
				}
			}
			else
			{
				bLoopDetectedInKF = false;

                pLastMap->mnLoopNumNotFound++;
				if (pLastMap->mnLoopNumNotFound >= 2)
				{
                    pLastMap->mpLoopLastCurrentKF->SetErase();
                    pLastMap->mpLoopMatchedKF->SetErase();
                    pLastMap->mnLoopNumCoincidences = 0;
                    pLastMap->mvpLoopMatchedMPs.clear();
                    pLastMap->mvpLoopMPs.clear();
                    pLastMap->mnLoopNumNotFound = 0;
				}

			}
		}

        bool bMergeDetectedInKF = false;
        if (mnMergeNumCoincidences > 0)
        {
            std::cout << "LoopV3::MergeCoincidences::start" << std::endl;
            // Find from the last KF candidates
            BaseSLAM::Optimization::SE3Quat mTcl = CommonUtils::DataConverter::toSE3Quat(kf->GetPose() * mpMergeLastCurrentKF->GetPoseInverse());

            BaseSLAM::Optimization::Sim3 gScl(mTcl.GetRotation(), mTcl.GetTranslation(), 1.0);
            BaseSLAM::Optimization::Sim3 gScw = gScl * mg2oMergeSlw;
            int numProjMatches = 0;
            std::vector<MapPoint*> vpMatchedMPs;
            bool bCommonRegion = DetectAndReffineSim3FromLastKF(kf, mpMergeMatchedKF, gScw, numProjMatches, mvpMergeMPs, vpMatchedMPs);
            if (bCommonRegion)
            {
                bMergeDetectedInKF = true;

                mnMergeNumCoincidences++;
                mpMergeLastCurrentKF->SetErase();
                mpMergeLastCurrentKF = kf;
                mg2oMergeSlw = gScw;
                mvpMergeMatchedMPs = vpMatchedMPs;

                bMergeDetected = mnMergeNumCoincidences >= 3;
            }
            else
            {
                bMergeDetected = false;
                bMergeDetectedInKF = false;

                mnMergeNumNotFound++;
                if (mnMergeNumNotFound >= 2)
                {
                    mpMergeLastCurrentKF->SetErase();
                    mpMergeMatchedKF->SetErase();
                    mnMergeNumCoincidences = 0;
                    mvpMergeMatchedMPs.clear();
                    mvpMergeMPs.clear();
                    mnMergeNumNotFound = 0;
                }


            }
        }
        
        if (bMergeDetected || bLoopDetected)
        {
            pKeyFrameDB->add(kf);
            return true;
        }

        //TODO: This is only necessary if we use a minimun score for pick the best candidates
        const std::vector<KeyFrame*> vpConnectedKeyFrames = kf->GetVectorCovisibleKeyFrames();

        // Extract candidates from the bag of words
        std::vector<KeyFrame*> vpMergeBowCand, vpLoopBowCand;
        if (!bMergeDetectedInKF || !bLoopDetectedInKF)
        {
            // Search in BoW
            //std::cout << "LoopV3::DetectNBestCandidates::Start" << std::endl;
            pKeyFrameDB->DetectNBestCandidates(kf, vpLoopBowCand, vpMergeBowCand, 3);
            //std::cout << "LoopV3::DetectNBestCandidates::" << vpLoopBowCand.size() << " " << vpMergeBowCand.size() << std::endl;
        }
         
        // Check the BoW candidates if the geometric candidate list is empty
        //Loop candidates  
        if (!bLoopDetectedInKF && !vpLoopBowCand.empty())
        {
            bLoopDetected = DetectCommonRegionsFromBoW(kf, vpLoopBowCand, pLastMap->mpLoopMatchedKF, pLastMap->mpLoopLastCurrentKF, pLastMap->mg2oLoopSlw, pLastMap->mnLoopNumCoincidences, pLastMap->mvpLoopMPs, pLastMap->mvpLoopMatchedMPs);
            //std::cout << "LoopV3::DetectCommonRegionsFromBoW::Loop::" <<bLoopDetected<< std::endl;
        }
        // Merge candidates
        if (!bMergeDetectedInKF && !vpMergeBowCand.empty())
        {   
            //std::cout << "Merge Test Start" << std::endl;
            bMergeDetected = DetectCommonRegionsFromBoW(kf, vpMergeBowCand, mpMergeMatchedKF, mpMergeLastCurrentKF, mg2oMergeSlw, mnMergeNumCoincidences, mvpMergeMPs, mvpMergeMatchedMPs);
            //std::cout << "LoopV3::DetectCommonRegionsFromBoW::Merge::" << bMergeDetected << std::endl;
        }

        pKeyFrameDB->add(kf);

        if (bMergeDetected || bLoopDetected)
        {
            return true;
        }

        kf->SetErase();
        kf->mbCurrentPlaceRecognition = false;

        return false;
	}
    bool LoopCloserV3::DetectCommonRegionsFromBoW(KeyFrame* pKF, std::vector<KeyFrame*>& vpBowCand, KeyFrame*& pMatchedKF2, KeyFrame*& pLastCurrentKF, BaseSLAM::Optimization::Sim3& g2oScw,
        int& nNumCoincidences, std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs)
    {
        //해결
        bool mbFixScale = false;
        //해결

        int nBoWMatches = 20;
        int nBoWInliers = 15;
        int nSim3Inliers = 20;
        int nProjMatches = 50;
        int nProjOptMatches = 80;

        std::set<KeyFrame*> spConnectedKeyFrames = pKF->GetConnectedKeyFrames();

        int nNumCovisibles = 10;

        // Varibles to select the best numbe
        KeyFrame* pBestMatchedKF = nullptr;
        int nBestMatchesReproj = 0;
        int nBestNumCoindicendes = 0;
        BaseSLAM::Optimization::Sim3 g2oBestScw;
        std::vector<MapPoint*> vpBestMapPoints;
        std::vector<MapPoint*> vpBestMatchedMapPoints;

        int numCandidates = vpBowCand.size();
        std::vector<int> vnStage(numCandidates, 0);
        std::vector<int> vnMatchesStage(numCandidates, 0);

        int index = 0;
        //Verbose::PrintMess("BoW candidates: There are " + to_string(vpBowCand.size()) + " possible candidates ", Verbose::VERBOSITY_DEBUG);
        for (KeyFrame* pKFi : vpBowCand)
        {
            if (!pKFi || pKFi->isBad())
                continue;

            // std::cout << "KF candidate: " << pKFi->mnId << std::endl;
            // Current KF against KF with covisibles version
            std::vector<KeyFrame*> vpCovKFi = pKFi->GetBestCovisibilityKeyFrames(nNumCovisibles);
            if (vpCovKFi.empty())
            {
                std::cout << "Covisible list empty" << std::endl;
                vpCovKFi.push_back(pKFi);
            }
            else
            {
                vpCovKFi.push_back(vpCovKFi[0]);
                vpCovKFi[0] = pKFi;
            }


            bool bAbortByNearKF = false;
            for (int j = 0; j < vpCovKFi.size(); ++j)
            {
                if (spConnectedKeyFrames.find(vpCovKFi[j]) != spConnectedKeyFrames.end())
                {
                    bAbortByNearKF = true;
                    break;
                }
            }
            if (bAbortByNearKF)
            {
                //std::cout << "Check BoW aborted because is close to the matched one " << std::endl;
                continue;
            }
            //std::cout << "Check BoW continue because is far to the matched one " << std::endl;


            std::vector<std::vector<MapPoint*> > vvpMatchedMPs;
            vvpMatchedMPs.resize(vpCovKFi.size());
            std::set<MapPoint*> spMatchedMPi;
            int numBoWMatches = 0;

            KeyFrame* pMostBoWMatchesKF = pKFi;
            int nMostBoWNumMatches = 0;

            std::vector<MapPoint*> vpMatchedPoints = std::vector<MapPoint*>(pKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));
            std::vector<KeyFrame*> vpKeyFrameMatchedMP = std::vector<KeyFrame*>(pKF->GetMapPointMatches().size(), static_cast<KeyFrame*>(NULL));

            int nIndexMostBoWMatchesKF = 0;
            for (int j = 0; j < vpCovKFi.size(); ++j)
            {
                if (!vpCovKFi[j] || vpCovKFi[j]->isBad())
                    continue;

                int num = SearchPoints::SearchKeyFrameByBoW(pKF, vpCovKFi[j], vvpMatchedMPs[j],0.9);
                
                if (num > nMostBoWNumMatches)
                {
                    nMostBoWNumMatches = num;
                    nIndexMostBoWMatchesKF = j;
                }
            }

            for (int j = 0; j < vpCovKFi.size(); ++j)
            {
                for (int k = 0; k < vvpMatchedMPs[j].size(); ++k)
                {
                    MapPoint* pMPi_j = vvpMatchedMPs[j][k];
                    if (!pMPi_j || pMPi_j->isBad())
                        continue;

                    if (spMatchedMPi.find(pMPi_j) == spMatchedMPi.end())
                    {
                        spMatchedMPi.insert(pMPi_j);
                        numBoWMatches++;

                        vpMatchedPoints[k] = pMPi_j;
                        vpKeyFrameMatchedMP[k] = vpCovKFi[j];
                    }
                }
            }

            //pMostBoWMatchesKF = vpCovKFi[pMostBoWMatchesKF];
            
            if (numBoWMatches >= nBoWMatches) // TODO pick a good threshold
            {
                // Geometric validation
                bool bFixedScale = mbFixScale;
                
                Sim3Solver solver = Sim3Solver(pKF, pMostBoWMatchesKF, vpMatchedPoints, bFixedScale, vpKeyFrameMatchedMP);
                solver.SetRansacParameters(0.99, nBoWInliers, 300); // at least 15 inliers

                bool bNoMore = false;
                bool bConverge = false;
                std::vector<bool> vbInliers;
                int nInliers;
                cv::Mat mTcm;
                while (!bConverge && !bNoMore)
                {
                    mTcm = solver.iterate(20, bNoMore, vbInliers, nInliers, bConverge);
                    //Verbose::PrintMess("BoW guess: Solver achieve " + to_string(nInliers) + " geometrical inliers among " + to_string(nBoWInliers) + " BoW matches", Verbose::VERBOSITY_DEBUG);
                }

                if (bConverge)
                {
                    //std::cout << "Check BoW: SolverSim3 converged" << std::endl;

                    //Verbose::PrintMess("BoW guess: Convergende with " + to_string(nInliers) + " geometrical inliers among " + to_string(nBoWInliers) + " BoW matches", Verbose::VERBOSITY_DEBUG);
                    // Match by reprojection
                    vpCovKFi.clear();
                    vpCovKFi = pMostBoWMatchesKF->GetBestCovisibilityKeyFrames(nNumCovisibles);
                    vpCovKFi.push_back(pMostBoWMatchesKF);
                    std::set<KeyFrame*> spCheckKFs(vpCovKFi.begin(), vpCovKFi.end());

                    //std::cout << "There are " << vpCovKFi.size() <<" near KFs" << std::endl;

                    std::set<MapPoint*> spMapPoints;
                    std::vector<MapPoint*> vpMapPoints;
                    std::vector<KeyFrame*> vpKeyFrames;
                    for (KeyFrame* pCovKFi : vpCovKFi)
                    {
                        for (MapPoint* pCovMPij : pCovKFi->GetMapPointMatches())
                        {
                            if (!pCovMPij || pCovMPij->isBad())
                                continue;

                            if (spMapPoints.find(pCovMPij) == spMapPoints.end())
                            {
                                spMapPoints.insert(pCovMPij);
                                vpMapPoints.push_back(pCovMPij);
                                vpKeyFrames.push_back(pCovKFi);
                            }
                        }
                    }

                    //std::cout << "There are " << vpKeyFrames.size() <<" KFs which view all the mappoints" << std::endl;

                    cv::Mat tmpT = cv::Mat::eye(4, 4, CV_32FC1);
                    solver.GetEstimatedRotation().copyTo(tmpT.rowRange(0, 3).colRange(0, 3));
                    solver.GetEstimatedTranslation().copyTo(tmpT.rowRange(0, 3).col(3));
                    auto solverQuat(CommonUtils::DataConverter::toSE3Quat(tmpT));
                    auto matchedQuat(CommonUtils::DataConverter::toSE3Quat(pMostBoWMatchesKF->GetPose()));

                    BaseSLAM::Optimization::Sim3 gScm(solverQuat.GetRotation(), solverQuat.GetTranslation(), (double)solver.GetEstimatedScale());
                    BaseSLAM::Optimization::Sim3 gSmw(matchedQuat.GetRotation(), matchedQuat.GetTranslation(), 1.0);
                    BaseSLAM::Optimization::Sim3 gScw = gScm * gSmw; // Similarity matrix of current from the world position
                    BaseSLAM::Optimization::Sim3 mScw = gScw;

                    std::vector<MapPoint*> vpMatchedMP;
                    vpMatchedMP.resize(pKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));
                    std::vector<KeyFrame*> vpMatchedKF;
                    vpMatchedKF.resize(pKF->GetMapPointMatches().size(), static_cast<KeyFrame*>(NULL));
                    int numProjMatches = SearchPoints::SearchByProjection(pKF, CommonUtils::DataConverter::toCvMat(mScw), vpMapPoints, vpKeyFrames, vpMatchedMP, vpMatchedKF, 8, 1.5);
                    
                    //std::cout <<"BoW: " << numProjMatches << " matches between " << vpMapPoints.size() << " points with coarse Sim3" << std::endl;

                    if (numProjMatches >= nProjMatches)
                    {
                        // Optimize Sim3 transformation with every matches
                        Eigen::Matrix<double, 7, 7> mHessian7x7;

                        bool bFixedScale = mbFixScale;
                        
                        int numOptMatches = Optimizer::OptimizeSim3(pKF, pKFi, vpMatchedMP, gScm, 10, mbFixScale);

                        if (numOptMatches >= nSim3Inliers)
                        {
                            auto quati(CommonUtils::DataConverter::toSE3Quat(pMostBoWMatchesKF->GetPose()));
                            BaseSLAM::Optimization::Sim3 gSmw(quati.GetRotation(), quati.GetTranslation(), 1.0);
                            BaseSLAM::Optimization::Sim3 gScw = gScm * gSmw; // Similarity matrix of current from the world position
                            BaseSLAM::Optimization::Sim3 mScw = (gScw);

                            std::vector<MapPoint*> vpMatchedMP;
                            vpMatchedMP.resize(pKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));
                            int numProjOptMatches = SearchPoints::SearchKeyByProjection(pKF, CommonUtils::DataConverter::toCvMat(mScw), vpMapPoints, vpMatchedMP, 5, 1.0);

                            if (numProjOptMatches >= nProjOptMatches)
                            {
                                int max_x = -1, min_x = 1000000;
                                int max_y = -1, min_y = 1000000;
                                for (MapPoint* pMPi : vpMatchedMP)
                                {
                                    if (!pMPi || pMPi->isBad())
                                    {
                                        continue;
                                    }

                                    int index = pMPi->GetIndexInKeyFrame(pKFi);
                                    if (index >= 0)
                                    {
                                        int coord_x = pKFi->mvKeysUn[index].pt.x;
                                        if (coord_x < min_x)
                                        {
                                            min_x = coord_x;
                                        }
                                        if (coord_x > max_x)
                                        {
                                            max_x = coord_x;
                                        }
                                        int coord_y = pKFi->mvKeysUn[index].pt.y;
                                        if (coord_y < min_y)
                                        {
                                            min_y = coord_y;
                                        }
                                        if (coord_y > max_y)
                                        {
                                            max_y = coord_y;
                                        }
                                    }
                                }

                                int nNumKFs = 0;
                                //vpMatchedMPs = vpMatchedMP;
                                //vpMPs = vpMapPoints;
                                // Check the Sim3 transformation with the current KeyFrame covisibles
                                std::vector<KeyFrame*> vpCurrentCovKFs = pKF->GetBestCovisibilityKeyFrames(nNumCovisibles);

                                int j = 0;
                                while (nNumKFs < 3 && j < vpCurrentCovKFs.size())
                                {
                                    KeyFrame* pKFj = vpCurrentCovKFs[j];
                                    BaseSLAM::Optimization::SE3Quat mTjc = CommonUtils::DataConverter::toSE3Quat(pKFj->GetPose() * pKF->GetPoseInverse());
                                    BaseSLAM::Optimization::Sim3 gSjc(mTjc.GetRotation(), mTjc.GetTranslation(), 1.0);
                                    BaseSLAM::Optimization::Sim3 gSjw = gSjc * gScw;
                                    int numProjMatches_j = 0;
                                    std::vector<MapPoint*> vpMatchedMPs_j;
                                    bool bValid = DetectCommonRegionsFromLastKF(pKFj, pMostBoWMatchesKF, gSjw, numProjMatches_j, vpMapPoints, vpMatchedMPs_j);

                                    if (bValid)
                                    {

                                        BaseSLAM::Optimization::SE3Quat Tc_w = CommonUtils::DataConverter::toSE3Quat(pKF->GetPose());
                                        BaseSLAM::Optimization::SE3Quat Tw_cj = CommonUtils::DataConverter::toSE3Quat(pKFj->GetPoseInverse());
                                        BaseSLAM::Optimization::SE3Quat Tc_cj = Tc_w * Tw_cj;
                                        Eigen::Vector3d vector_dist = Tc_cj.translation();
                                        nNumKFs++;
                                    }
                                    j++;
                                }

                                if (nNumKFs < 3)
                                {
                                    vnStage[index] = 8;
                                    vnMatchesStage[index] = nNumKFs;
                                }

                                if (nBestMatchesReproj < numProjOptMatches)
                                {
                                    nBestMatchesReproj = numProjOptMatches;
                                    nBestNumCoindicendes = nNumKFs;
                                    pBestMatchedKF = pMostBoWMatchesKF;
                                    g2oBestScw = gScw;
                                    vpBestMapPoints = vpMapPoints;
                                    vpBestMatchedMapPoints = vpMatchedMP;
                                }
                            }
                        }
                    }
                }
                /*else
                {
                    std::cout << "LoopV3=Sim3=Converge=" << bConverge << std::endl;
                }*/

                /*else
                {
                    Verbose::PrintMess("BoW candidate: it don't match with the current one", Verbose::VERBOSITY_DEBUG);
                }*/
            }
            index++;
        }
        
        //std::cout << "TEST=" << nBestMatchesReproj << " " << nBestNumCoindicendes << std::endl;
        
        if (nBestMatchesReproj > 0)
        {
            pLastCurrentKF = pKF;
            nNumCoincidences = nBestNumCoindicendes;
            pMatchedKF2 = pBestMatchedKF;
            if(pBestMatchedKF)
                pMatchedKF2->SetNotErase();
            g2oScw = g2oBestScw;
            vpMPs = vpBestMapPoints;
            vpMatchedMPs = vpBestMatchedMapPoints;

            return nNumCoincidences >= 3;
        }
        else
        {
            int maxStage = -1;
            int maxMatched;
            for (int i = 0; i < vnStage.size(); ++i)
            {
                if (vnStage[i] > maxStage)
                {
                    maxStage = vnStage[i];
                    maxMatched = vnMatchesStage[i];
                }
            }
        }
        return false;
    }

    bool LoopCloserV3::DetectCommonRegionsFromLastKF(KeyFrame* pCurrentKF, KeyFrame* pMatchedKF, BaseSLAM::Optimization::Sim3& gScw, int& nNumProjMatches,
        std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs)
    {
        std::set<MapPoint*> spAlreadyMatchedMPs(vpMatchedMPs.begin(), vpMatchedMPs.end());
        nNumProjMatches = FindMatchesByProjection(pCurrentKF, pMatchedKF, gScw, spAlreadyMatchedMPs, vpMPs, vpMatchedMPs);

        int nProjMatches = 30;
        if (nNumProjMatches >= nProjMatches)
        {
            return true;
        }

        return false;
    }

	bool LoopCloserV3::DetectAndReffineSim3FromLastKF(KeyFrame* pCurrentKF, KeyFrame* pMatchedKF, BaseSLAM::Optimization::Sim3& gScw, int& nNumProjMatches,
		std::vector<MapPoint*>& vpMPs, std::vector<MapPoint*>& vpMatchedMPs)
	{
		std::set<MapPoint*> spAlreadyMatchedMPs;
		nNumProjMatches = FindMatchesByProjection(pCurrentKF, pMatchedKF, gScw, spAlreadyMatchedMPs, vpMPs, vpMatchedMPs);

		int nProjMatches = 30;
		int nProjOptMatches = 50;
		int nProjMatchesRep = 100;

		if (nNumProjMatches >= nProjMatches)
		{
			//Verbose::PrintMess("Sim3 reffine: There are " + to_string(nNumProjMatches) + " initial matches ", Verbose::VERBOSITY_DEBUG);
			BaseSLAM::Optimization::SE3Quat mTwm = CommonUtils::DataConverter::toSE3Quat(pMatchedKF->GetPoseInverse());// = pMatchedKF->GetPoseInverse().cast<double>();
			BaseSLAM::Optimization::Sim3 gSwm(mTwm.GetRotation(), mTwm.GetTranslation(), 1.0);
			BaseSLAM::Optimization::Sim3 gScm = gScw * gSwm;
			Eigen::Matrix<double, 7, 7> mHessian7x7;

			bool bFixedScale = pCurrentKF->GetMap()->mbFixScale;;       // TODO CHECK; Solo para el monocular inertial
			int numOptMatches = Optimizer::OptimizeSim3(pCurrentKF, pMatchedKF, vpMatchedMPs, gScm, 10, bFixedScale);
			
			if (numOptMatches > nProjOptMatches)
			{
				BaseSLAM::Optimization::Sim3 gScw_estimation(gScw.rotation(), gScw.translation(), 1.0);

				std::vector<MapPoint*> vpMatchedMP;
				vpMatchedMP.resize(pCurrentKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));

				nNumProjMatches = FindMatchesByProjection(pCurrentKF, pMatchedKF, gScw_estimation, spAlreadyMatchedMPs, vpMPs, vpMatchedMPs);
				if (nNumProjMatches >= nProjMatchesRep)
				{
					gScw = gScw_estimation;
					return true;
				}
			}
		}
		return false;
	}
	int LoopCloserV3::FindMatchesByProjection(KeyFrame* pCurrentKF, KeyFrame* pMatchedKFw, BaseSLAM::Optimization::Sim3& g2oScw,
		std::set<MapPoint*>& spMatchedMPinOrigin, std::vector<MapPoint*>& vpMapPoints, std::vector<MapPoint*>& vpMatchedMapPoints)
	{
		int nNumCovisibles = 10;
		std::vector<KeyFrame*> vpCovKFm = pMatchedKFw->GetBestCovisibilityKeyFrames(nNumCovisibles);
		int nInitialCov = vpCovKFm.size();
		vpCovKFm.push_back(pMatchedKFw);
		std::set<KeyFrame*> spCheckKFs(vpCovKFm.begin(), vpCovKFm.end());
		std::set<KeyFrame*> spCurrentCovisbles = pCurrentKF->GetConnectedKeyFrames();
		if (nInitialCov < nNumCovisibles)
		{
			for (int i = 0; i < nInitialCov; ++i)
			{
				std::vector<KeyFrame*> vpKFs = vpCovKFm[i]->GetBestCovisibilityKeyFrames(nNumCovisibles);
				int nInserted = 0;
				int j = 0;
				while (j < vpKFs.size() && nInserted < nNumCovisibles)
				{
					if (spCheckKFs.find(vpKFs[j]) == spCheckKFs.end() && spCurrentCovisbles.find(vpKFs[j]) == spCurrentCovisbles.end())
					{
						spCheckKFs.insert(vpKFs[j]);
						++nInserted;
					}
					++j;
				}
				vpCovKFm.insert(vpCovKFm.end(), vpKFs.begin(), vpKFs.end());
			}
		}
		std::set<MapPoint*> spMapPoints;
		vpMapPoints.clear();
		vpMatchedMapPoints.clear();
		for (KeyFrame* pKFi : vpCovKFm)
		{
			for (MapPoint* pMPij : pKFi->GetMapPointMatches())
			{
				if (!pMPij || pMPij->isBad())
					continue;

				if (spMapPoints.find(pMPij) == spMapPoints.end())
				{
					spMapPoints.insert(pMPij);
					vpMapPoints.push_back(pMPij);
				}
			}
		}

		cv::Mat mScw = CommonUtils::DataConverter::toCvMat(g2oScw);
		vpMatchedMapPoints.resize(pCurrentKF->GetMapPointMatches().size(), static_cast<MapPoint*>(NULL));
		int num_matches = SearchPoints::SearchKeyByProjection(pCurrentKF, mScw, vpMapPoints, vpMatchedMapPoints, 3, 1.5);

		return num_matches;
	}
    void LoopCloserV3::MergeLocal(SLAM* sys, MapManager* mpMapManager, KeyFrame* pKF)
    {
        std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();
        long long ts = start.time_since_epoch().count();
        int numTemporalKFs = 25; //Temporal KFs in the local window if the map is inertial.

        //Relationship to rebuild the essential graph, it is used two times, first in the local window and later in the rest of the map
        KeyFrame* pNewChild;
        KeyFrame* pNewParent;

        std::vector<KeyFrame*> vpLocalCurrentWindowKFs;
        std::vector<KeyFrame*> vpMergeConnectedKFs;

        auto map = pKF->GetMap();

        // Flag that is true only when we stopped a running BA, in this case we need relaunch at the end of the merge
        bool bRelaunchBA = false;

        //Verbose::PrintMess("MERGE-VISUAL: Check Full Bundle Adjustment", Verbose::VERBOSITY_DEBUG);
        // If a Global Bundle Adjustment is running, abort it
        map->RequestStop();
        if (map->isRunningGBA())
        {
            std::unique_lock<std::mutex> lock(map->mMutexGBA);
            map->mbStopGBA = true;

            map->mnFullBAIdx++;

            if (map->mpThreadGBA)
            {
                map->mpThreadGBA->detach();
                delete map->mpThreadGBA;
            }
            bRelaunchBA = true;
        }
        
        // Merge map will become in the new active map with the local window of KFs and MPs from the current map.
        // Later, the elements of the current map will be transform to the new active map reference, in order to keep real time tracking
        Map* pCurrentMap = pKF->GetMap();
        Map* pMergeMap = mpMergeMatchedKF->GetMap();

        pMergeMap->mnNumLoopClosingFrames++;

        //std::cout << "Merge local, Active map: " << pCurrentMap->GetId() << std::endl;
        //std::cout << "Merge local, Non-Active map: " << pMergeMap->GetId() << std::endl;

        // Ensure current keyframe is updated
        pKF->UpdateConnections();

        //Get the current KF and its neighbors(visual->covisibles; inertial->temporal+covisibles)
        std::set<KeyFrame*> spLocalWindowKFs;
        //Get MPs in the welding area from the current map
        std::set<MapPoint*> spLocalWindowMPs;
        spLocalWindowKFs.insert(pKF);

        std::vector<KeyFrame*> vpCovisibleKFs = pKF->GetBestCovisibilityKeyFrames(numTemporalKFs);
        spLocalWindowKFs.insert(vpCovisibleKFs.begin(), vpCovisibleKFs.end());
        spLocalWindowKFs.insert(pKF);
        const int nMaxTries = 5;
        int nNumTries = 0;
        while (spLocalWindowKFs.size() < numTemporalKFs && nNumTries < nMaxTries)
        {
            std::vector<KeyFrame*> vpNewCovKFs;
            vpNewCovKFs.empty();
            for (KeyFrame* pKFi : spLocalWindowKFs)
            {
                std::vector<KeyFrame*> vpKFiCov = pKFi->GetBestCovisibilityKeyFrames(numTemporalKFs / 2);
                for (KeyFrame* pKFcov : vpKFiCov)
                {
                    if (pKFcov && !pKFcov->isBad() && spLocalWindowKFs.find(pKFcov) == spLocalWindowKFs.end())
                    {
                        vpNewCovKFs.push_back(pKFcov);
                    }

                }
            }

            spLocalWindowKFs.insert(vpNewCovKFs.begin(), vpNewCovKFs.end());
            nNumTries++;
        }

        for (KeyFrame* pKFi : spLocalWindowKFs)
        {
            if (!pKFi || pKFi->isBad())
                continue;

            std::set<MapPoint*> spMPs = pKFi->GetMapPoints();
            spLocalWindowMPs.insert(spMPs.begin(), spMPs.end());
        }

        //std::cout << "[Merge]: Ma = " << to_string(pCurrentMap->GetId()) << "; #KFs = " << to_string(spLocalWindowKFs.size()) << "; #MPs = " << to_string(spLocalWindowMPs.size()) << std::endl;

        std::set<KeyFrame*> spMergeConnectedKFs;
        spMergeConnectedKFs.insert(mpMergeMatchedKF);

        vpCovisibleKFs = mpMergeMatchedKF->GetBestCovisibilityKeyFrames(numTemporalKFs);
        spMergeConnectedKFs.insert(vpCovisibleKFs.begin(), vpCovisibleKFs.end());
        spMergeConnectedKFs.insert(mpMergeMatchedKF);
        nNumTries = 0;
        while (spMergeConnectedKFs.size() < numTemporalKFs && nNumTries < nMaxTries)
        {
            std::vector<KeyFrame*> vpNewCovKFs;
            for (KeyFrame* pKFi : spMergeConnectedKFs)
            {
                std::vector<KeyFrame*> vpKFiCov = pKFi->GetBestCovisibilityKeyFrames(numTemporalKFs / 2);
                for (KeyFrame* pKFcov : vpKFiCov)
                {
                    if (pKFcov && !pKFcov->isBad() && spMergeConnectedKFs.find(pKFcov) == spMergeConnectedKFs.end())
                    {
                        vpNewCovKFs.push_back(pKFcov);
                    }

                }
            }

            spMergeConnectedKFs.insert(vpNewCovKFs.begin(), vpNewCovKFs.end());
            nNumTries++;
        }

        std::set<MapPoint*> spMapPointMerge;
        for (KeyFrame* pKFi : spMergeConnectedKFs)
        {
            std::set<MapPoint*> vpMPs = pKFi->GetMapPoints();
            spMapPointMerge.insert(vpMPs.begin(), vpMPs.end());
        }

        std::vector<MapPoint*> vpCheckFuseMapPoint;
        vpCheckFuseMapPoint.reserve(spMapPointMerge.size());
        std::copy(spMapPointMerge.begin(), spMapPointMerge.end(), std::back_inserter(vpCheckFuseMapPoint));

        //std::cout << "[Merge]: Mm = " << to_string(pMergeMap->GetId()) << "; #KFs = " << to_string(spMergeConnectedKFs.size()) << "; #MPs = " << to_string(spMapPointMerge.size()) << std::endl;

        //
        BaseSLAM::Optimization::SE3Quat Twc(CommonUtils::DataConverter::toSE3Quat(pKF->GetPoseInverse()));
        BaseSLAM::Optimization::Sim3 g2oNonCorrectedSwc(Twc.GetRotation(), Twc.GetTranslation(), 1.0);
        BaseSLAM::Optimization::Sim3 g2oNonCorrectedScw = g2oNonCorrectedSwc.inverse();
        BaseSLAM::Optimization::Sim3 g2oCorrectedScw = mg2oMergeScw; //TODO Check the transformation

        KeyFrameAndPose vCorrectedSim3, vNonCorrectedSim3;
        vCorrectedSim3[pKF] = g2oCorrectedScw;
        vNonCorrectedSim3[pKF] = g2oNonCorrectedScw;

        for (KeyFrame* pKFi : spLocalWindowKFs)
        {
            if (!pKFi || pKFi->isBad())
            {
                //Verbose::PrintMess("Bad KF in correction", Verbose::VERBOSITY_DEBUG);
                continue;
            }

            if (pKFi->GetMap() != pCurrentMap){
                //Verbose::PrintMess("Other map KF, this should't happen", Verbose::VERBOSITY_DEBUG);
            }
            BaseSLAM::Optimization::Sim3 g2oCorrectedSiw;

            if (pKFi != pKF)
            {
                BaseSLAM::Optimization::SE3Quat Tiw = (CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
                BaseSLAM::Optimization::Sim3 g2oSiw(Tiw.GetRotation(), Tiw.GetTranslation(), 1.0);
                //Pose without correction
                vNonCorrectedSim3[pKFi] = g2oSiw;

                BaseSLAM::Optimization::SE3Quat Tic = Tiw * Twc;
                BaseSLAM::Optimization::Sim3 g2oSic(Tic.GetRotation(), Tic.GetTranslation(), 1.0);
                g2oCorrectedSiw = g2oSic * mg2oMergeScw;
                vCorrectedSim3[pKFi] = g2oCorrectedSiw;
            }
            else
            {
                g2oCorrectedSiw = g2oCorrectedScw;
            }
            pKFi->mTcwMerge = CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose());

            // Update keyframe pose with corrected Sim3. First transform Sim3 to SE3 (scale translation)
            double s = g2oCorrectedSiw.scale();
            pKFi->mfScale = s;
            BaseSLAM::Optimization::SE3Quat correctedTiw(g2oCorrectedSiw.rotation(), g2oCorrectedSiw.translation() / s);

            pKFi->mTcwMerge = correctedTiw;

            //TODO DEBUG to know which are the KFs that had been moved to the other map
        }

        int numPointsWithCorrection = 0;

        //for(MapPoint* pMPi : spLocalWindowMPs)
        std::set<MapPoint*>::iterator itMP = spLocalWindowMPs.begin();
        while (itMP != spLocalWindowMPs.end())
        {
            MapPoint* pMPi = *itMP;
            if (!pMPi || pMPi->isBad())
            {
                itMP = spLocalWindowMPs.erase(itMP);
                continue;
            }

            KeyFrame* pKFref = pMPi->GetReferenceKeyFrame();
            if (vCorrectedSim3.find(pKFref) == vCorrectedSim3.end())
            {
                itMP = spLocalWindowMPs.erase(itMP);
                numPointsWithCorrection++;
                continue;
            }
            BaseSLAM::Optimization::Sim3 g2oCorrectedSwi = vCorrectedSim3[pKFref].inverse();
            BaseSLAM::Optimization::Sim3 g2oNonCorrectedSiw = vNonCorrectedSim3[pKFref];

            // Project with non-corrected pose and project back with corrected pose
            Eigen::Vector3d P3Dw = Converter::toVector3d(pMPi->GetWorldPos());
            Eigen::Vector3d normal = Converter::toVector3d(pMPi->GetNormal());
            Eigen::Vector3d eigCorrectedP3Dw = g2oCorrectedSwi.map(g2oNonCorrectedSiw.map(P3Dw));
            Eigen::Quaterniond Rcor = g2oCorrectedSwi.rotation() * g2oNonCorrectedSiw.rotation();

            pMPi->mPosMerge = eigCorrectedP3Dw;
            pMPi->mNormalVectorMerge = Rcor * normal;

            itMP++;
        }
       
        int nBeforeKF = pMergeMap->GetAllKeyFrames().size();
        int nBeforeID = pMergeMap->mnId;
        {
            std::unique_lock<std::mutex> currentLock(pCurrentMap->mMutexMapUpdate); // We update the current map with the Merge information
            std::unique_lock<std::mutex> mergeLock(pMergeMap->mMutexMapUpdate); // We remove the Kfs and MPs in the merged area from the old map

            //std::cout << "Merge local window: " << spLocalWindowKFs.size() << std::endl;
            //std::cout << "[Merge]: init merging maps " << std::endl;
            for (KeyFrame* pKFi : spLocalWindowKFs)
            {
                if (!pKFi || pKFi->isBad())
                {
                    //std::cout << "Bad KF in correction" << std::endl;
                    continue;
                }

                //std::cout << "KF id: " << pKFi->mnId << std::endl;

                pKFi->mTcwBefMerge = CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose());
                pKFi->mTwcBefMerge = CommonUtils::DataConverter::toSE3Quat(pKFi->GetPoseInverse());
                //pKFi->SetPose(pKFi->mTcwMerge);

                // Make sure connections are updated
                pKFi->UpdateMap(pMergeMap);
                pKFi->mnMergeCorrectedForKF = pKF->mnId;
                pMergeMap->AddKeyFrame(pKFi);
                //코드 추가하기
                pCurrentMap->RemoveKeyFrame(pKFi);

            }

            for (MapPoint* pMPi : spLocalWindowMPs)
            {
                if (!pMPi || pMPi->isBad())
                    continue;
                pMPi->mPosMerge;
                
                pMPi->SetWorldPos(Converter::toCvMat(pMPi->mPosMerge));
                pMPi->SetNormalVector(Converter::toCvMat(pMPi->mNormalVectorMerge));
                pMPi->UpdateMap(pMergeMap);
                pMergeMap->AddMapPoint(pMPi);
                pCurrentMap->RemoveMapPoint(pMPi);
            }

            //map manager에 구현
            auto spAllDevices = pCurrentMap->mSetConnectedDevices.Get();
            for (auto user : spAllDevices) {
                sys->RemoveMap(user->userName);
                sys->AddMap(user->userName, pMergeMap);
                user->SetMap(pMergeMap);
                pCurrentMap->RemoveDevice(user);
                pMergeMap->AddDevice(user);
            }
            mpMapManager->ChangeMap(pMergeMap);
            mpMapManager->SetMapBad(pCurrentMap);
            pMergeMap->IncreaseChangeIndex();
            //TODO for debug
            pMergeMap->ChangeId(pCurrentMap->GetId());

            //std::cout << "[Merge]: merging maps finished" << std::endl;
        }

        //Rebuild the essential graph in the local window
        pCurrentMap->GetOriginKF()->SetFirstConnection(false);
        pNewChild = pKF->GetParent(); // Old parent, it will be the new child of this KF
        pNewParent = pKF; // Old child, now it will be the parent of its own parent(we need eliminate this KF from children list in its old parent)
        pKF->ChangeParent(mpMergeMatchedKF);
        while (pNewChild)
        {
            pNewChild->EraseChild(pNewParent); // We remove the relation between the old parent and the new for avoid loop
            KeyFrame* pOldParent = pNewChild->GetParent();

            pNewChild->ChangeParent(pNewParent);

            pNewParent = pNewChild;
            pNewChild = pOldParent;

        }

        //Update the connections between the local window
        mpMergeMatchedKF->UpdateConnections();

        vpMergeConnectedKFs = mpMergeMatchedKF->GetVectorCovisibleKeyFrames();
        vpMergeConnectedKFs.push_back(mpMergeMatchedKF);
        //vpCheckFuseMapPoint.reserve(spMapPointMerge.size());
        //std::copy(spMapPointMerge.begin(), spMapPointMerge.end(), std::back_inserter(vpCheckFuseMapPoint));

        // Project MapPoints observed in the neighborhood of the merge keyframe
        // into the current keyframe and neighbors using corrected poses.
        // Fuse duplications.
        ////해결해야 함
        SearchAndFuse(vCorrectedSim3, vpCheckFuseMapPoint);

        // Update connectivity
        for (KeyFrame* pKFi : spLocalWindowKFs)
        {
            if (!pKFi || pKFi->isBad())
                continue;

            pKFi->UpdateConnections();
        }
        for (KeyFrame* pKFi : spMergeConnectedKFs)
        {
            if (!pKFi || pKFi->isBad())
                continue;

            pKFi->UpdateConnections();
        }

        bool bStop = false;
        vpLocalCurrentWindowKFs.clear();
        vpMergeConnectedKFs.clear();
        std::copy(spLocalWindowKFs.begin(), spLocalWindowKFs.end(), std::back_inserter(vpLocalCurrentWindowKFs));
        std::copy(spMergeConnectedKFs.begin(), spMergeConnectedKFs.end(), std::back_inserter(vpMergeConnectedKFs));
        
        Optimizer::LocalBundleAdjustment(pKF, vpLocalCurrentWindowKFs, vpMergeConnectedKFs, &bStop,ts);

        pCurrentMap->mLCState = (LoopClosingState::merged);

        // Loop closed. Release Local Mapping.
        std::cout << "MapMerge = " << pMergeMap->mnId << " " << nBeforeID << "==" << pMergeMap->GetAllKeyFrames().size()<< ", " << nBeforeKF <<" "<< pCurrentMap->GetAllKeyFrames().size() << std::endl;
        map->Release();

        //Update the non critical area from the current map to the merged map
        std::vector<KeyFrame*> vpCurrentMapKFs = pCurrentMap->GetAllKeyFrames();
        std::vector<MapPoint*> vpCurrentMapMPs = pCurrentMap->GetAllMapPoints();

        if (vpCurrentMapKFs.size() == 0) {}
        else {
            std::cout << "LoopV3::Test::1" << std::endl;
            if (pKF->mpCamera->mCamSensor == BaseSLAM::CameraSensor::MONOCULAR)
            {
                std::unique_lock<std::mutex> currentLock(pCurrentMap->mMutexMapUpdate); // We update the current map with the Merge information

                for (KeyFrame* pKFi : vpCurrentMapKFs)
                {
                    if (!pKFi || pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
                    {
                        continue;
                    }

                    BaseSLAM::Optimization::Sim3 g2oCorrectedSiw;
                    BaseSLAM::Optimization::SE3Quat Tiw(CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
                    BaseSLAM::Optimization::Sim3 g2oSiw(Tiw.GetRotation(), Tiw.GetTranslation(), 1.0);
                    //Pose without correction
                    vNonCorrectedSim3[pKFi] = g2oSiw;

                    BaseSLAM::Optimization::SE3Quat Tic = Tiw * Twc;
                    BaseSLAM::Optimization::Sim3 g2oSim(Tic.GetRotation(), Tic.GetTranslation(), 1.0);
                    g2oCorrectedSiw = g2oSim * mg2oMergeScw;
                    vCorrectedSim3[pKFi] = g2oCorrectedSiw;

                    // Update keyframe pose with corrected Sim3. First transform Sim3 to SE3 (scale translation)
                    double s = g2oCorrectedSiw.scale();

                    pKFi->mfScale = s;

                    BaseSLAM::Optimization::SE3Quat correctedTiw(g2oCorrectedSiw.rotation(), g2oCorrectedSiw.translation() / s);

                    pKFi->mTcwBefMerge = CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose());
                    pKFi->mTwcBefMerge = CommonUtils::DataConverter::toSE3Quat(pKFi->GetPoseInverse());
                    pKFi->SetPose(CommonUtils::DataConverter::toCvMat(correctedTiw));

                }
                for (MapPoint* pMPi : vpCurrentMapMPs)
                {
                    if (!pMPi || pMPi->isBad() || pMPi->GetMap() != pCurrentMap)
                        continue;

                    KeyFrame* pKFref = pMPi->GetReferenceKeyFrame();
                    BaseSLAM::Optimization::Sim3 g2oCorrectedSwi = vCorrectedSim3[pKFref].inverse();
                    BaseSLAM::Optimization::Sim3 g2oNonCorrectedSiw = vNonCorrectedSim3[pKFref];

                    // Project with non-corrected pose and project back with corrected pose
                    Eigen::Vector3d P3Dw = Converter::toVector3d(pMPi->GetWorldPos());
                    Eigen::Vector3d eigCorrectedP3Dw = g2oCorrectedSwi.map(g2oNonCorrectedSiw.map(P3Dw));
                    pMPi->SetWorldPos(Converter::toCvMat(eigCorrectedP3Dw));
                    pMPi->UpdateNormalAndDepth();
                }
            }
            std::cout << "LoopV3::Test::2" << std::endl;

            map->RequestStop();
            
            {
                // Get Merge Map Mutex
                std::unique_lock<std::mutex> currentLock(pCurrentMap->mMutexMapUpdate); // We update the current map with the Merge information
                std::unique_lock<std::mutex> mergeLock(pMergeMap->mMutexMapUpdate); // We remove the Kfs and MPs in the merged area from the old map

                //std::cout << "Merge outside KFs: " << vpCurrentMapKFs.size() << std::endl;
                for (KeyFrame* pKFi : vpCurrentMapKFs)
                {
                    if (!pKFi || pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
                    {
                        continue;
                    }
                    //std::cout << "KF id: " << pKFi->mnId << std::endl;

                    // Make sure connections are updated
                    pKFi->UpdateMap(pMergeMap);
                    pMergeMap->AddKeyFrame(pKFi);
                    pCurrentMap->RemoveKeyFrame(pKFi);
                }

                for (MapPoint* pMPi : vpCurrentMapMPs)
                {
                    if (!pMPi || pMPi->isBad())
                        continue;

                    pMPi->UpdateMap(pMergeMap);
                    pMergeMap->AddMapPoint(pMPi);
                    pCurrentMap->RemoveMapPoint(pMPi);
                }
            }
            map->Release();
            std::cout << "LoopV3::Test::3" << std::endl;
        }

        ////해결해야 함.
        if (bRelaunchBA && (pCurrentMap->KeyFramesInMap() < 200 && mpMapManager->CountMaps() == 1))
        {
            // Launch a new thread to perform Global Bundle Adjustment
            pMergeMap->mbRunningGBA = true;
            pMergeMap->mbFinishedGBA = false;
            pMergeMap->mbStopGBA = false;
            pMergeMap->mpThreadGBA = new std::thread(&LoopCloserV3::RunGlobalBundleAdjustment, sys->mpLoopCloserV3, sys, pMergeMap, pKF, pKF->mnId);
        }

        mpMergeMatchedKF->AddMergeEdge(pKF);
        pKF->AddMergeEdge(mpMergeMatchedKF);

        pCurrentMap->IncreaseChangeIndex();
        pMergeMap->IncreaseChangeIndex();
        pMergeMap->mnNumLoopClosingFrames--;
        mpMapManager->RemoveBadMaps();
    }

    void LoopCloserV3::SearchAndFuse(const KeyFrameAndPose& CorrectedPosesMap, std::vector<MapPoint*>& vpMapPoints)
    {
        for (KeyFrameAndPose::const_iterator mit = CorrectedPosesMap.begin(), mend = CorrectedPosesMap.end(); mit != mend; mit++)
        {
            KeyFrame* pKF = mit->first;
            Map* pMap = pKF->GetMap();

            BaseSLAM::Optimization::Sim3 g2oScw = mit->second;
            cv::Mat cvScw = CommonUtils::DataConverter::toCvMat(g2oScw);

            std::vector<MapPoint*> vpReplacePoints(vpMapPoints.size(), static_cast<MapPoint*>(nullptr));
            SearchPoints::Fuse(pKF, cvScw, vpMapPoints, vpReplacePoints, 4.0);

            // Get Map Mutex
            std::unique_lock<std::mutex> lock(pMap->mMutexMapUpdate);
            const int nLP = vpMapPoints.size();
            for (int i = 0; i < nLP; i++)
            {
                MapPoint* pRep = vpReplacePoints[i];
                if (pRep)
                {
                    pRep->Replace(vpMapPoints[i]);
                }
            }
        }
    }
    void LoopCloserV3::RunGlobalBundleAdjustment(SLAM* system, Map* map, KeyFrame* kf, int nLoopKF)
    {
        std::cout << "Starting Global Bundle Adjustment = " << map->mnFullBAIdx << std::endl;

        int idx = map->mnFullBAIdx;
        Optimizer::GlobalBundleAdjustemnt(map, 10, &map->mbStopGBA, nLoopKF, false);

        // Update all MapPoints and KeyFrames
        // Local Mapping was active during BA, that means that there might be new keyframes
        // not included in the Global BA and they are not consistent with the updated map.
        // We need to propagate the correction through the spanning tree
        {
            std::unique_lock<std::mutex> lock(map->mMutexGBA);
            if (idx != map->mnFullBAIdx)
                return;

            if (!map->mbStopGBA)
            {
                std::cout << "Global Bundle Adjustment finished = " << map->mnFullBAIdx << std::endl;
                std::cout << "Updating map ..." << std::endl;
                map->RequestStop();
                // Wait until Local Mapping has effectively stopped
                std::cout << "Stop Requested ..." << std::endl;
                while (!map->isStopped() && !map->isFinished())
                {
                    map->Stop();
                    std::cout << "Stop mapping!!" << std::endl;
                    Sleep(1000);
                }
                std::cout << "Lock Map Update1 ..." << std::endl;
                // Get Map Mutex
                std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
                std::cout << "Lock Map Update2 ..." << std::endl;
                // Correct keyframes starting at map first keyframe
                std::list<KeyFrame*> lpKFtoCheck(map->mvpKeyFrameOrigins.begin(), map->mvpKeyFrameOrigins.end());
                std::cout << "gba = 1" << std::endl;
                while (!lpKFtoCheck.empty())
                {
                    KeyFrame* pKF = lpKFtoCheck.front();
                    const std::set<KeyFrame*> sChilds = pKF->GetChilds();
                    cv::Mat Twc = pKF->GetPoseInverse();
                    for (std::set<KeyFrame*>::const_iterator sit = sChilds.begin(); sit != sChilds.end(); sit++)
                    {
                        KeyFrame* pChild = *sit;
                        if (pChild->mnBAGlobalForKF != nLoopKF)
                        {
                            cv::Mat Tchildc = pChild->GetPose() * Twc;
                            pChild->mTcwGBA = Tchildc * pKF->mTcwGBA;//*Tcorc*pKF->mTcwGBA;
                            pChild->mnBAGlobalForKF = nLoopKF;

                        }
                        lpKFtoCheck.push_back(pChild);
                    }

                    pKF->mTcwBefGBA = pKF->GetPose();
                    pKF->SetPose(pKF->mTcwGBA);
                    lpKFtoCheck.pop_front();
                }
                std::cout << "gba = 2" << std::endl;
                // Correct MapPoints
                const std::vector<MapPoint*> vpMPs = map->GetAllMapPoints();
                std::cout << "gba =3" << std::endl;
                for (size_t i = 0; i < vpMPs.size(); i++)
                {
                    MapPoint* pMP = vpMPs[i];

                    if (pMP->isBad())
                        continue;

                    if (pMP->mnBAGlobalForKF == nLoopKF)
                    {
                        // If optimized by Global BA, just update
                        pMP->SetWorldPos(pMP->mPosGBA);
                    }
                    else
                    {
                        // Update according to the correction of its reference keyframe
                        KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();

                        if (pRefKF->mnBAGlobalForKF != nLoopKF)
                            continue;

                        // Map to non-corrected camera
                        cv::Mat Rcw = pRefKF->mTcwBefGBA.rowRange(0, 3).colRange(0, 3);
                        cv::Mat tcw = pRefKF->mTcwBefGBA.rowRange(0, 3).col(3);
                        cv::Mat Xc = Rcw * pMP->GetWorldPos() + tcw;

                        // Backproject using corrected camera
                        cv::Mat Twc = pRefKF->GetPoseInverse();
                        cv::Mat Rwc = Twc.rowRange(0, 3).colRange(0, 3);
                        cv::Mat twc = Twc.rowRange(0, 3).col(3);

                        pMP->SetWorldPos(Rwc * Xc + twc);
                    }
                }
                std::cout << "gba = 4" << std::endl;
                map->InformNewBigChange();
                std::cout << "gba = 5" << std::endl;
                map->Release();
                map->mnLastLoopKFid = kf->mnId;
                std::cout << "gba = 6" << std::endl;
                std::cout << "Map updated!" << std::endl;
            }

            map->mbFinishedGBA = true;
            map->mbRunningGBA = false;
        }
    }
    
    void LoopCloserV3::SearchAndFuse(Map* map, const KeyFrameAndPose& CorrectedPosesMap)
    {
        for (KeyFrameAndPose::const_iterator mit = CorrectedPosesMap.begin(), mend = CorrectedPosesMap.end(); mit != mend; mit++)
        {
            KeyFrame* pKF = mit->first;

            BaseSLAM::Optimization::Sim3 g2oScw = mit->second;
            cv::Mat cvScw = CommonUtils::DataConverter::toCvMat(g2oScw);

            std::vector<MapPoint*> vpReplacePoints(map->mvpLoopMapPoints.size(), static_cast<MapPoint*>(nullptr));
            SearchPoints::Fuse(pKF, cvScw, map->mvpLoopMapPoints, vpReplacePoints, 4.0);

            // Get Map Mutex
            std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
            const int nLP = map->mvpLoopMapPoints.size();
            for (int i = 0; i < nLP; i++)
            {
                MapPoint* pRep = vpReplacePoints[i];
                if (pRep)
                {
                    pRep->Replace(map->mvpLoopMapPoints[i]);
                }
            }
        }
    }
    void LoopCloserV3::CorrectLoop(SLAM* system, Map* map, KeyFrame* kf)
    {

        std::cout << "Loop detected!" << std::endl;

        // Send a stop signal to Local Mapping
        // Avoid new keyframes are inserted while correcting the loop
        map->RequestStop();

        // If a Global Bundle Adjustment is running, abort it
        if (map->isRunningGBA())
        {
            std::unique_lock<std::mutex> lock(map->mMutexGBA);
            map->mbStopGBA = true;

            map->mnFullBAIdx++;

            if (map->mpThreadGBA)
            {
                map->mpThreadGBA->detach();
                delete map->mpThreadGBA;
            }
        }

        // Wait until Local Mapping has effectively stopped
        while (!map->isStopped())
        {
            map->Stop();
            std::cout << "Stop mapping!!" << std::endl;
            Sleep(1000);
        }

        // Ensure current keyframe is updated
        kf->UpdateConnections();

        // Retrive keyframes connected to the current keyframe and compute corrected Sim3 pose by propagation
        map->mvpCurrentConnectedKFs = kf->GetVectorCovisibleKeyFrames();
        map->mvpCurrentConnectedKFs.push_back(kf);

        KeyFrameAndPose CorrectedSim3, NonCorrectedSim3;
        CorrectedSim3[kf] = map->mg2oLoopScw;
        cv::Mat Twc = kf->GetPoseInverse();

        BaseSLAM::Optimization::SE3Quat correctedTcw(map->mg2oLoopScw.GetRotation(), map->mg2oLoopScw.GetTranslation() / map->mg2oLoopScw.GetScale());
        kf->SetPose(CommonUtils::DataConverter::toCvMat(correctedTcw));

        {
            std::cout << "Correct start" << std::endl;

            // Get Map Mutex
            std::unique_lock < std::mutex > lock(map->mMutexMapUpdate);

            for (auto vit = map->mvpCurrentConnectedKFs.begin(), vend = map->mvpCurrentConnectedKFs.end(); vit != vend; vit++)
            {
                KeyFrame* pKFi = *vit;

                cv::Mat Tiw = pKFi->GetPose();

                if (pKFi != kf)
                {
                    cv::Mat Tic = Tiw * Twc;
                    cv::Mat Ric = Tic.rowRange(0, 3).colRange(0, 3);
                    cv::Mat tic = Tic.rowRange(0, 3).col(3);
                    BaseSLAM::Optimization::Sim3 g2oSic(Converter::toMatrix3d(Ric), Converter::toVector3d(tic), 1.0);
                    BaseSLAM::Optimization::Sim3 g2oCorrectedSiw = g2oSic * map->mg2oLoopScw;
                    //Pose corrected with the Sim3 of the loop closure
                    CorrectedSim3[pKFi] = g2oCorrectedSiw;
                }

                cv::Mat Riw = Tiw.rowRange(0, 3).colRange(0, 3);
                cv::Mat tiw = Tiw.rowRange(0, 3).col(3);
                BaseSLAM::Optimization::Sim3 g2oSiw(Converter::toMatrix3d(Riw), Converter::toVector3d(tiw), 1.0);
                //Pose without correction
                NonCorrectedSim3[pKFi] = g2oSiw;
            }

            std::cout << "Correct " << CorrectedSim3.size() << std::endl;

            // Correct all MapPoints obsrved by current keyframe and neighbors, so that they align with the other side of the loop
            for (KeyFrameAndPose::iterator mit = CorrectedSim3.begin(), mend = CorrectedSim3.end(); mit != mend; mit++)
            {
                KeyFrame* pKFi = mit->first;
                BaseSLAM::Optimization::Sim3 g2oCorrectedSiw = mit->second;
                BaseSLAM::Optimization::Sim3 g2oCorrectedSwi = g2oCorrectedSiw.inverse();

                BaseSLAM::Optimization::Sim3 g2oSiw = NonCorrectedSim3[pKFi];

                std::vector<MapPoint*> vpMPsi = pKFi->GetMapPointMatches();
                for (size_t iMP = 0, endMPi = vpMPsi.size(); iMP < endMPi; iMP++)
                {
                    MapPoint* pMPi = vpMPsi[iMP];
                    if (!pMPi)
                        continue;
                    if (pMPi->isBad())
                        continue;
                    if (pMPi->mnCorrectedByKF == kf->mnId)
                        continue;

                    // Project with non-corrected pose and project back with corrected pose
                    cv::Mat P3Dw = pMPi->GetWorldPos();
                    Eigen::Matrix<double, 3, 1> eigP3Dw = Converter::toVector3d(P3Dw);
                    Eigen::Matrix<double, 3, 1> eigCorrectedP3Dw = g2oCorrectedSwi.map(g2oSiw.map(eigP3Dw));

                    cv::Mat cvCorrectedP3Dw = Converter::toCvMat(eigCorrectedP3Dw);
                    pMPi->SetWorldPos(cvCorrectedP3Dw);
                    pMPi->mnCorrectedByKF = kf->mnId;
                    pMPi->mnCorrectedReference = pKFi->mnId;
                    pMPi->UpdateNormalAndDepth();
                }

                // Update keyframe pose with corrected Sim3. First transform Sim3 to SE3 (scale translation)
                Eigen::Matrix3d eigR = g2oCorrectedSiw.rotation().toRotationMatrix();
                Eigen::Vector3d eigt = g2oCorrectedSiw.translation();
                double s = g2oCorrectedSiw.scale();

                eigt *= (1. / s); //[R t/s;0 1]

                cv::Mat correctedTiw = Converter::toCvSE3(eigR, eigt);

                pKFi->SetPose(correctedTiw);

                // Make sure connections are updated
                pKFi->UpdateConnections();
            }
            map->IncreaseChangeIndex();

            // Start Loop Fusion
            // Update matched map points and replace if duplicated
            for (size_t i = 0; i < map->mvpLoopMatchedMPs.size(); i++)
            {
                if (map->mvpLoopMatchedMPs[i])
                {
                    MapPoint* pLoopMP = map->mvpLoopMatchedMPs[i];
                    MapPoint* pCurMP = kf->GetMapPoint(i);
                    if (pCurMP)
                        pCurMP->Replace(pLoopMP);
                    else
                    {
                        kf->AddMapPoint(pLoopMP, i);
                        pLoopMP->AddObservation(kf, i);
                        pLoopMP->ComputeDistinctiveDescriptors();
                    }
                }
            }

        }
        
        // Project MapPoints observed in the neighborhood of the loop keyframe
        // into the current keyframe and neighbors using corrected poses.
        // Fuse duplications.
        SearchAndFuse(CorrectedSim3, map->mvpLoopMapPoints);


        // After the MapPoint fusion, new links in the covisibility graph will appear attaching both sides of the loop
        std::map<KeyFrame*, std::set<KeyFrame*> > LoopConnections;

        std::cout << "Loop MP = " << map->mvpCurrentConnectedKFs.size() << std::endl;
        for (auto vit = map->mvpCurrentConnectedKFs.begin(), vend = map->mvpCurrentConnectedKFs.end(); vit != vend; vit++)
        {
            KeyFrame* pKFi = *vit;
            std::vector<KeyFrame*> vpPreviousNeighbors = pKFi->GetVectorCovisibleKeyFrames();

            // Update connections. Detect new links.
            pKFi->UpdateConnections();
            LoopConnections[pKFi] = pKFi->GetConnectedKeyFrames();
            for (auto vit_prev = vpPreviousNeighbors.begin(), vend_prev = vpPreviousNeighbors.end(); vit_prev != vend_prev; vit_prev++)
            {
                LoopConnections[pKFi].erase(*vit_prev);
            }
            for (auto vit2 = map->mvpCurrentConnectedKFs.begin(), vend2 = map->mvpCurrentConnectedKFs.end(); vit2 != vend2; vit2++)
            {
                LoopConnections[pKFi].erase(*vit2);
            }
        }


        // Optimize graph
        Optimizer::OptimizeEssentialGraph(map, map->mpLoopMatchedKF, kf, NonCorrectedSim3, CorrectedSim3, LoopConnections, map->mbFixScale);

        std::cout << "Essential Graph!!" << std::endl;

        map->InformNewBigChange();

        // Add loop edge
        map->mpLoopMatchedKF->AddLoopEdge(kf);
        kf->AddLoopEdge(map->mpLoopMatchedKF);

        // Launch a new thread to perform Global Bundle Adjustment
        map->mbRunningGBA = true;
        map->mbFinishedGBA = false;
        map->mbStopGBA = false;
        map->mpThreadGBA = new std::thread(&LoopCloserV3::RunGlobalBundleAdjustment, system->mpLoopCloserV3, system, map, kf, kf->mnId);//

        // Loop closed. Release Local Mapping.
        //230211 변경. 이게 쓰레드인데 여기서 해제하면 안될거 같음.
        //map->Release();
        //map->mnLastLoopKFid = kf->mnId;
    }
}